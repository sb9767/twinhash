#!/usr/bin/env python3
"""Run one AgentBench agent with lightweight invocation instrumentation."""

from __future__ import annotations

import argparse
import asyncio
import copy
import csv
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from oit.trace_utils import (
    EventBuilder,
    flatten_text,
    message_components,
    object_summary,
    openai_messages,
    usage_details,
    usage_tokens,
)

# src/integration/agentbench_probe.py -> parents[2] is the repo root. Computed
# locally (not imported from experiments/common/paths.py) because src/ code
# must not import from experiments/.
ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = Path(os.environ.get("TWINHASH_THIRD_PARTY", ROOT / "third_party"))
AGENTBENCH_ROOT = Path(os.environ.get("AGENTBENCH_ROOT", str(THIRD_PARTY / "AgentBench")))
AGENTBENCH_SCRIPTS = AGENTBENCH_ROOT / "scripts"
if str(AGENTBENCH_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(AGENTBENCH_SCRIPTS))

# canonical_prefix_runtime.py is AgentBench-harness-local code (captured as
# part of src/integration/patches/AgentBench.patch), not part of oit/.
from canonical_prefix_runtime import CanonicalPrefixRuntime, content_digest, tool_output_candidates

REPO_ROOT = AGENTBENCH_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class ProbeState:
    llm_calls: int = 0
    llm_stream_calls: int = 0
    llm_invoke_calls: int = 0
    llm_async_calls: int = 0
    llm_time_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    tool_calls: int = 0
    external_tool_calls: int = 0
    finish_tool_calls: int = 0
    tool_time_s: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)
    tool_object_registry: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_object_registry_lock: Any = field(default_factory=threading.Lock, repr=False)
    llm_seed_lock: Any = field(default_factory=threading.Lock, repr=False)
    llm_prompt_occurrences: dict[str, int] = field(default_factory=dict)
    current_sample_index: int = 0
    current_sample_key: str = ""
    canonical_prefix_calls: int = 0
    canonical_prefix_applied_calls: int = 0
    canonical_prefix_active_objects: int = 0
    canonical_prefix_replacements: int = 0
    canonical_prefix_fallback_calls: int = 0
    llm_error_calls: int = 0

    def tool_object_snapshot(self) -> dict[str, dict[str, Any]]:
        with self.tool_object_registry_lock:
            return dict(self.tool_object_registry)

    def sample_metadata(self) -> dict[str, Any]:
        return {
            "sample_index": self.current_sample_index,
            "sample_key": self.current_sample_key,
        }

    def begin_sample(self, question: Any) -> None:
        previous_task_id = self.current_sample_key or (
            str(self.current_sample_index) if self.current_sample_index else ""
        )
        self.current_sample_index += 1
        self.current_sample_key = str(
            object_summary(question, "sample").get("sample_digest", "")
        )
        if P_OBJECT is not None and previous_task_id:
            P_OBJECT.end_task(previous_task_id)
        if TRACE is not None:
            self.events.append(
                TRACE.event(
                    "control",
                    "sample_start",
                    0.0,
                    **self.sample_metadata(),
                    **object_summary(question, "question"),
                )
            )

    def add_usage(self, message: Any) -> None:
        prompt_tokens, completion_tokens, cached_prompt_tokens = usage_details(message)
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.cached_prompt_tokens += cached_prompt_tokens

    def record_llm(
        self,
        kind: str,
        elapsed: float,
        input_obj: Any = None,
        usage_obj: Any = None,
        call_site: str = "",
        response_obj: Any = None,
        request_params: dict[str, Any] | None = None,
        transform_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.llm_calls += 1
        self.llm_time_s += elapsed
        if kind in ("stream", "astream"):
            self.llm_stream_calls += 1
        elif kind in ("ainvoke",):
            self.llm_async_calls += 1
        else:
            self.llm_invoke_calls += 1
        if usage_obj is not None:
            self.add_usage(usage_obj)
        prompt_tokens, completion_tokens, cached_prompt_tokens = (
            usage_details(usage_obj) if usage_obj is not None else (0, 0, 0)
        )
        transform_metadata = dict(transform_metadata or {})
        self.llm_error_calls += int(bool(transform_metadata.get("llm_error")))
        if transform_metadata.get("canonical_prefix_mode") in {"control", "canonical"}:
            self.canonical_prefix_calls += 1
            self.canonical_prefix_applied_calls += int(transform_metadata.get("canonical_prefix_applied", 0) or 0)
            self.canonical_prefix_active_objects += int(transform_metadata.get("canonical_prefix_active_objects", 0) or 0)
            self.canonical_prefix_replacements += int(transform_metadata.get("canonical_prefix_replacements", 0) or 0)
            self.canonical_prefix_fallback_calls += int(bool(transform_metadata.get("canonical_prefix_fallback")))
        component_values = list(input_obj) if isinstance(input_obj, (list, tuple)) else [input_obj]
        component_text = [flatten_text(value) for value in component_values]
        embedded_tool_objects = []
        for digest, entry in self.tool_object_snapshot().items():
            matching_indices = [
                index
                for index, text in enumerate(component_text)
                if entry["text"] and entry["text"] in text
            ]
            if matching_indices:
                embedded_tool_objects.append(
                    {
                        "digest": digest,
                        "content_digest": entry["content_digest"],
                        "content": entry["text"],
                        "name": entry["name"],
                        "bytes": entry["bytes"],
                        "component_index": matching_indices[0],
                        "component_indices": matching_indices,
                    }
                )
        components = message_components(input_obj)
        if TRACE is None:
            event = {
                "kind": f"llm_{kind}",
                "elapsed_s": elapsed,
                "usage_prompt_tokens": prompt_tokens,
                "usage_completion_tokens": completion_tokens,
                "usage_cached_prompt_tokens": cached_prompt_tokens,
                "call_site": call_site,
                "prompt_components": components,
                "embedded_tool_objects": embedded_tool_objects,
                **transform_metadata,
            }
        else:
            event = TRACE.event(
                "llm",
                kind,
                elapsed,
                usage_prompt_tokens=prompt_tokens,
                usage_completion_tokens=completion_tokens,
                usage_cached_prompt_tokens=cached_prompt_tokens,
                call_site=call_site,
                request_params=request_params or {},
                **self.sample_metadata(),
                prompt_components=components,
                embedded_tool_objects=embedded_tool_objects,
                **transform_metadata,
                **object_summary(input_obj, "prompt"),
                **object_summary(response_obj if response_obj is not None else usage_obj, "response"),
            )
        self.events.append(event)
        if REPLAY_OUTPUT is not None:
            replay_row = {
                "schema_version": "agentbench_frozen_request_v1",
                "backend": TRACE.backend if TRACE is not None else "",
                "agent_key": TRACE.agent_key if TRACE is not None else "",
                "event_id": event.get("event_id"),
                "start_offset_s": event.get("start_offset_s"),
                "end_offset_s": event.get("end_offset_s"),
                "call_site": call_site,
                "messages": openai_messages(input_obj),
                "request_params": request_params or {},
                "observed_response_token_est": event.get("response_token_est", 0),
            }
            REPLAY_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            with REPLAY_OUTPUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(replay_row, ensure_ascii=False) + "\n")

    def record_tool(
        self,
        name: str,
        elapsed: float,
        source: str,
        input_obj: Any = None,
        output_obj: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.tool_calls += 1
        self.tool_time_s += elapsed
        normalized = (name or "").lower()
        output_summary = object_summary(output_obj, "output")
        if normalized in ("finish", "reset"):
            self.finish_tool_calls += 1
        else:
            self.external_tool_calls += 1
        if TRACE is None:
            event = {"kind": "tool", "name": name, "source": source, "elapsed_s": elapsed}
        else:
            event = TRACE.event(
                "tool",
                normalized or "unknown",
                elapsed,
                name=name,
                source=source,
                is_external_tool=normalized not in ("finish", "reset"),
                is_finish_or_reset=normalized in ("finish", "reset"),
                **self.sample_metadata(),
                **object_summary(input_obj, "input"),
                **output_summary,
                **(metadata or {}),
            )
        self.events.append(event)
        if normalized not in ("finish", "reset"):
            for source_path, output_text in tool_output_candidates(output_obj):
                digest = content_digest(output_text)
                with self.tool_object_registry_lock:
                    self.tool_object_registry[digest] = {
                        "name": name,
                        "bytes": len(output_text.encode("utf-8", errors="replace")),
                        "text": output_text,
                        "content_digest": digest,
                        "source": source_path,
                    }


STATE = ProbeState()
TRACE: EventBuilder | None = None
P_OBJECT: Any = None
REPLAY_OUTPUT: Path | None = None
CANONICAL_PREFIX: CanonicalPrefixRuntime | None = None
REQUEST_SEED_BASE: int | None = None
SOURCE_FETCH_CONCURRENCY = 0
SOURCE_FETCH_SEMAPHORE: threading.Semaphore | None = None


def _current_task_id() -> str | None:
    """task_id for P_OBJECT's task scope: the current sample's digest, once a
    sample boundary has actually been observed for the active agent (LATS via
    HotpotWikiEnv.reset, ReAct/LLMCompiler via their own run_agent entry
    points -- see _install_sample_boundary_patches). Returns None before that
    first boundary (current_sample_index == 0): a task-scoped tool is then
    ineligible (OITRuntime.lookup's own rule) rather than silently sharing
    one constant task_id ("0") across the whole run -- which is exactly the
    original runtime's global-sharing behavior this revision means to
    replace for these tools."""
    if STATE.current_sample_index == 0:
        return None
    return STATE.current_sample_key or str(STATE.current_sample_index)


def _last_human_message(messages: Any) -> str:
    """Best-effort question text from a LangChain-style message list, for
    run_react's run_agent (its own `query` kwarg is already the question for
    every call site in run_react.py, but the patch below falls back to this
    for any future/other caller that omits it)."""
    for item in reversed(list(messages or [])):
        if isinstance(item, (tuple, list)) and len(item) == 2:
            role, content = item
        else:
            role = str(getattr(item, "type", getattr(item, "role", "")))
            content = getattr(item, "content", item)
        if str(role).lower() in ("human", "user"):
            return content
    return ""


def _install_wikipedia_user_agent_patch() -> None:
    user_agent = "AgentBench-Artifact-Validation/0.1 (research artifact validation; contact: artifact@example.com)"
    try:
        import wikipedia
        import wikipedia.wikipedia as wikipedia_internal

        wikipedia.set_user_agent(user_agent)
        wikipedia_internal.USER_AGENT = user_agent
    except Exception:
        pass

    import requests

    original_get = requests.get
    last_wikipedia_request = {"time": 0.0}

    def get(url: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(url, str) and "wikipedia.org" in url:
            wait = 1.0 - (time.perf_counter() - last_wikipedia_request["time"])
            if wait > 0:
                time.sleep(wait)
            headers = dict(kwargs.pop("headers", {}) or {})
            headers["User-Agent"] = user_agent
            kwargs["headers"] = headers
            response = original_get(url, *args, **kwargs)
            last_wikipedia_request["time"] = time.perf_counter()
            if response.status_code in (403, 429, 500, 502, 503, 504):
                time.sleep(2.0)
                response = original_get(url, *args, **kwargs)
                last_wikipedia_request["time"] = time.perf_counter()
            return response
        return original_get(url, *args, **kwargs)

    requests.get = get


def _install_llm_patches() -> None:
    from langchain_openai import ChatOpenAI

    original_invoke = ChatOpenAI.invoke
    original_ainvoke = ChatOpenAI.ainvoke
    original_stream = ChatOpenAI.stream
    original_astream = ChatOpenAI.astream

    def call_input(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if args:
            return args[0]
        for key in ("input", "messages", "prompt"):
            if key in kwargs:
                return kwargs[key]
        return {"args": args, "kwargs": kwargs}

    def agent_call_site() -> str:
        frame = sys._getframe(2)
        while frame is not None:
            filename = frame.f_code.co_filename.replace("\\", "/")
            marker = "/src/agents/"
            if marker in filename:
                relative = filename.split(marker, 1)[1]
                return f"{relative}:{frame.f_code.co_name}"
            frame = frame.f_back
        return ""

    def request_params(llm: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        params = {
            "temperature": getattr(llm, "temperature", None),
            "max_tokens": getattr(llm, "max_tokens", None),
        }
        for key in ("temperature", "max_tokens", "stop", "seed"):
            if key in kwargs:
                params[key] = kwargs[key]
        return {key: value for key, value in params.items() if value is not None}

    def backend_kwargs(kwargs: dict[str, Any], call_site: str) -> dict[str, Any]:
        if TRACE is None or not TRACE.backend.startswith("B3_KVFlow"):
            return kwargs
        updated = dict(kwargs)
        extra_body = dict(updated.get("extra_body") or {})
        extra_body["agent_id"] = f"{TRACE.agent_key}:{call_site or 'llm'}"
        updated["extra_body"] = extra_body
        return updated

    def seeded_kwargs(input_obj: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        if REQUEST_SEED_BASE is None or "seed" in kwargs:
            return kwargs
        prompt_digest = str(object_summary(input_obj, "prompt").get("prompt_digest", "0"))
        with STATE.llm_seed_lock:
            occurrence = STATE.llm_prompt_occurrences.get(prompt_digest, 0)
            STATE.llm_prompt_occurrences[prompt_digest] = occurrence + 1
        digest_seed = int(prompt_digest[:8] or "0", 16)
        updated = dict(kwargs)
        updated["seed"] = int((REQUEST_SEED_BASE + digest_seed + occurrence) % (2**31 - 1))
        return updated

    def transformed_call(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Any, tuple[Any, ...], dict[str, Any], dict[str, Any]]:
        input_obj = call_input(args, kwargs)
        if CANONICAL_PREFIX is None:
            return input_obj, args, kwargs, {}
        transformed = CANONICAL_PREFIX.transform(input_obj, STATE.tool_object_snapshot())
        if args:
            updated_args = (transformed.value, *args[1:])
            updated_kwargs = kwargs
        else:
            updated_args = args
            updated_kwargs = dict(kwargs)
            for key in ("input", "messages", "prompt"):
                if key in updated_kwargs:
                    updated_kwargs[key] = transformed.value
                    break
        return transformed.value, updated_args, updated_kwargs, transformed.metadata

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        input_obj, args, kwargs, transform_metadata = transformed_call(args, kwargs)
        call_site = agent_call_site()
        kwargs = seeded_kwargs(input_obj, kwargs)
        kwargs = backend_kwargs(kwargs, call_site)
        params = request_params(self, kwargs)
        start = time.perf_counter()
        try:
            result = original_invoke(self, *args, **kwargs)
        except Exception as exc:
            transform_metadata["llm_error"] = f"{type(exc).__name__}: {exc}"
            STATE.record_llm(
                "invoke_error", time.perf_counter() - start, input_obj, None, call_site,
                {"error": transform_metadata["llm_error"]}, params, transform_metadata,
            )
            raise
        STATE.record_llm(
            "invoke", time.perf_counter() - start, input_obj, result, call_site, result, params,
            transform_metadata,
        )
        return result

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        input_obj, args, kwargs, transform_metadata = transformed_call(args, kwargs)
        call_site = agent_call_site()
        kwargs = seeded_kwargs(input_obj, kwargs)
        kwargs = backend_kwargs(kwargs, call_site)
        params = request_params(self, kwargs)
        start = time.perf_counter()
        try:
            result = await original_ainvoke(self, *args, **kwargs)
        except Exception as exc:
            transform_metadata["llm_error"] = f"{type(exc).__name__}: {exc}"
            STATE.record_llm(
                "ainvoke_error", time.perf_counter() - start, input_obj, None, call_site,
                {"error": transform_metadata["llm_error"]}, params, transform_metadata,
            )
            raise
        STATE.record_llm(
            "ainvoke", time.perf_counter() - start, input_obj, result, call_site, result, params,
            transform_metadata,
        )
        return result

    def stream(self, *args: Any, **kwargs: Any):
        input_obj, args, kwargs, transform_metadata = transformed_call(args, kwargs)
        call_site = agent_call_site()
        kwargs = seeded_kwargs(input_obj, kwargs)
        kwargs = backend_kwargs(kwargs, call_site)
        params = request_params(self, kwargs)
        start = time.perf_counter()
        last = None
        content: list[str] = []
        error = ""
        try:
            for chunk in original_stream(self, *args, **kwargs):
                last = chunk
                content.append(str(getattr(chunk, "content", "") or ""))
                yield chunk
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if error:
                transform_metadata["llm_error"] = error
            STATE.record_llm(
                "stream",
                time.perf_counter() - start,
                input_obj,
                last,
                call_site,
                {"content": "".join(content)},
                params,
                transform_metadata,
            )

    async def astream(self, *args: Any, **kwargs: Any):
        input_obj, args, kwargs, transform_metadata = transformed_call(args, kwargs)
        call_site = agent_call_site()
        kwargs = seeded_kwargs(input_obj, kwargs)
        kwargs = backend_kwargs(kwargs, call_site)
        params = request_params(self, kwargs)
        start = time.perf_counter()
        last = None
        content: list[str] = []
        error = ""
        try:
            async for chunk in original_astream(self, *args, **kwargs):
                last = chunk
                content.append(str(getattr(chunk, "content", "") or ""))
                yield chunk
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if error:
                transform_metadata["llm_error"] = error
            STATE.record_llm(
                "astream",
                time.perf_counter() - start,
                input_obj,
                last,
                call_site,
                {"content": "".join(content)},
                params,
                transform_metadata,
            )

    ChatOpenAI.invoke = invoke
    ChatOpenAI.ainvoke = ainvoke
    ChatOpenAI.stream = stream
    ChatOpenAI.astream = astream


def _install_t0_session_header_patch() -> None:
    """Scope the T0 response-cache proxy (oit/response_proxy.py) to the
    current sample/task -- the paper's IV-D rule is that an LLM-response hit
    must stay within its serving session (the proxy's key deliberately omits
    the seed to catch search repeats, so without a session boundary
    independent sessions would share one random sample). LangChain's
    ChatOpenAI ultimately calls the openai SDK's Completions.create (sync) /
    AsyncCompletions.create (async) no matter which of its own call shapes is
    used (plain .create, or .with_raw_response.create -- the latter wraps
    whatever `create` already is on the instance when it's constructed, so
    patching the class method here is still the one choke point); patching
    those two directly, instead of threading a header through
    ChatOpenAI.invoke/.ainvoke/.stream/.astream above, keeps this to one
    small, independent patch. A no-op (old behavior, no header) before the
    first sample boundary (_current_task_id() is None then) or for any call
    this harness doesn't make through these two methods."""
    from openai.resources.chat.completions.completions import AsyncCompletions, Completions

    original_create = Completions.create
    original_acreate = AsyncCompletions.create

    def _add_session_header(kwargs: dict[str, Any]) -> dict[str, Any]:
        session = _current_task_id()
        if not session:
            return kwargs
        headers = dict(kwargs.get("extra_headers") or {})
        headers.setdefault("X-TwinHash-Session", session)
        kwargs["extra_headers"] = headers
        return kwargs

    def create(self: Any, *args: Any, **kwargs: Any) -> Any:
        return original_create(self, *args, **_add_session_header(kwargs))

    async def acreate(self: Any, *args: Any, **kwargs: Any) -> Any:
        return await original_acreate(self, *args, **_add_session_header(kwargs))

    Completions.create = create
    AsyncCompletions.create = acreate


def _install_tool_patches() -> None:
    from langchain_core.tools import BaseTool
    from src.agents.LLMCompiler.task_fetching_unit import Task
    from src.agents.Reflexion.agent import ReflexionAgent

    original_run = BaseTool.run
    original_arun = BaseTool.arun
    original_task_call = Task.__call__
    original_reflexion_run_tool = ReflexionAgent.run_tool

    def should_count_base_tool(tool: Any) -> bool:
        module = type(tool).__module__
        # LLMCompiler wrappers are counted at Task.__call__ to avoid double counting.
        return module != "src.agents.LLMCompiler.tools.base"

    def object_lookup(name: str, input_obj: Any, tool_obj: Any = None) -> Any:
        if P_OBJECT is None or TRACE is None:
            return None
        return P_OBJECT.lookup(
            TRACE.task, name, input_obj, task_id=_current_task_id(), tool_obj=tool_obj
        )

    def object_metadata(lookup: Any) -> dict[str, Any]:
        return lookup.metadata() if lookup is not None else {}

    def run(self, *args: Any, **kwargs: Any) -> Any:
        if not should_count_base_tool(self):
            return original_run(self, *args, **kwargs)
        start = time.perf_counter()
        output = None
        error = None
        name = getattr(self, "name", type(self).__name__)
        from oit.runtime import semantic_tool_input

        input_obj = semantic_tool_input(args, kwargs)
        lookup = object_lookup(name, input_obj, tool_obj=self)
        try:
            reuse = False
            if lookup is not None and P_OBJECT.mode == "memoize":
                reuse = lookup.hit or P_OBJECT.wait(lookup)
            if reuse:
                output = lookup.output
                P_OBJECT.audit(lookup, lambda: original_run(self, *args, **kwargs))
            else:
                output = original_run(self, *args, **kwargs)
                if lookup is not None:
                    P_OBJECT.commit(lookup, output)
            return output
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if lookup is not None:
                P_OBJECT.abort(lookup)
            raise
        finally:
            STATE.record_tool(
                name,
                time.perf_counter() - start,
                "BaseTool.run",
                input_obj,
                output if error is None else {"error": error},
                object_metadata(lookup),
            )

    async def arun(self, *args: Any, **kwargs: Any) -> Any:
        if not should_count_base_tool(self):
            return await original_arun(self, *args, **kwargs)
        start = time.perf_counter()
        output = None
        error = None
        name = getattr(self, "name", type(self).__name__)
        from oit.runtime import semantic_tool_input

        input_obj = semantic_tool_input(args, kwargs)
        lookup = object_lookup(name, input_obj, tool_obj=self)
        try:
            reuse = False
            if lookup is not None and P_OBJECT.mode == "memoize":
                reuse = lookup.hit or await asyncio.to_thread(P_OBJECT.wait, lookup)
            if reuse:
                output = lookup.output
            else:
                output = await original_arun(self, *args, **kwargs)
                if lookup is not None:
                    P_OBJECT.commit(lookup, output)
            return output
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if lookup is not None:
                P_OBJECT.abort(lookup)
            raise
        finally:
            STATE.record_tool(
                name,
                time.perf_counter() - start,
                "BaseTool.arun",
                input_obj,
                output if error is None else {"error": error},
                object_metadata(lookup),
            )

    async def task_call(self) -> Any:
        start = time.perf_counter()
        output = None
        error = None
        name = getattr(self, "name", "task")
        input_obj = {"args": list(self.args)}
        # LLMCompiler's own Task wraps the real tool as `self.tool`
        # (task_fetching_unit.Task.__call__: `await self.tool(*self.args)`).
        # For humaneval's "execute" (instantiate_task() in
        # LLMCompiler/utils/output_parser.py sets `tool=tool.func`, and
        # run_llmcompiler.py builds that Tool with `func=exe.ainvoke`), that's
        # a bound method whose __self__ is the actual ExecutorTool instance
        # hidden_inputs needs; "join" tasks have no tool object at all
        # (tool=lambda x: None), so this is None for them.
        tool_obj = getattr(self.tool, "__self__", None)
        lookup = object_lookup(name, input_obj, tool_obj=tool_obj)
        try:
            reuse = False
            if lookup is not None and P_OBJECT.mode == "memoize":
                reuse = lookup.hit or await asyncio.to_thread(P_OBJECT.wait, lookup)
            if reuse:
                output = lookup.output
            else:
                output = await original_task_call(self)
                if lookup is not None:
                    P_OBJECT.commit(lookup, output)
            return output
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if lookup is not None:
                P_OBJECT.abort(lookup)
            raise
        finally:
            if not getattr(self, "is_join", False):
                STATE.record_tool(
                    name,
                    time.perf_counter() - start,
                    "LLMCompiler.Task",
                    input_obj,
                    output if error is None else {"error": error},
                    {
                        "node_id": f"task:{self.idx}",
                        "parent_id": (
                            f"task:{next(iter(self.dependencies))}"
                            if self.dependencies
                            else ""
                        ),
                        "dependency_node_ids": [f"task:{idx}" for idx in self.dependencies],
                        "dependency_count": len(self.dependencies),
                        "is_join": bool(self.is_join),
                        **object_metadata(lookup),
                    },
                )

    def reflexion_run_tool(self, tool: Any, argument: Any) -> Any:
        start = time.perf_counter()
        output = None
        error = None
        name = getattr(tool, "name", type(tool).__name__)
        input_obj = {"argument": argument}
        lookup = object_lookup(name, input_obj, tool_obj=tool)
        try:
            reuse = False
            if lookup is not None and P_OBJECT.mode == "memoize":
                reuse = lookup.hit or P_OBJECT.wait(lookup)
            if reuse:
                output = lookup.output
                P_OBJECT.audit(lookup, lambda: original_reflexion_run_tool(self, tool, argument))
            else:
                output = original_reflexion_run_tool(self, tool, argument)
                if lookup is not None:
                    P_OBJECT.commit(lookup, output)
            return output
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if lookup is not None:
                P_OBJECT.abort(lookup)
            raise
        finally:
            STATE.record_tool(
                name,
                time.perf_counter() - start,
                "Reflexion.run_tool",
                input_obj,
                output if error is None else {"error": error},
                object_metadata(lookup),
            )

    BaseTool.run = run
    BaseTool.arun = arun
    Task.__call__ = task_call
    ReflexionAgent.run_tool = reflexion_run_tool


def _install_wolfram_budget_guard() -> None:
    """A hard cap on real WolframAlpha network calls (for re-running the math cell).

    Opt-in: only activates when the WOLFRAM_BUDGET_CAP env var is set (no
    effect on other experiments). Since the campaign runs each arm as a
    separate process (re-invoking agentbench_probe.py), a process-local
    counter can't accumulate across arms -- a file-based counter plus flock
    enforces a hard cap that crosses processes. math_tools.py's
    WolframAlpha._direct_query is the only place a real network call
    actually happens, so that is the one place wrapped here. Once the cap is
    reached, a call returns a tool-error string immediately with no network
    request at all (the agent treats it as a failed tool call and keeps
    going -- no crash, and no further budget spent). Every call logs
    success/failure and the running count to a jsonl file, used for in-band
    "wolfram success rate" verification.
    """
    cap_str = os.environ.get("WOLFRAM_BUDGET_CAP", "").strip()
    if not cap_str:
        return
    cap = int(cap_str)
    counter_path = Path(
        os.environ.get(
            "WOLFRAM_BUDGET_COUNTER",
            str(ROOT / "results" / "raw" / "e9_t0_matrix" / "wolfram_budget" / "counter.txt"),
        )
    )
    counter_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = counter_path.with_name(counter_path.stem + "_log.jsonl")

    from src.tools.math_tools.math_tools import WolframAlpha

    original_direct_query = WolframAlpha._direct_query

    def guarded_direct_query(self: Any, query: str) -> str:
        import fcntl

        with counter_path.open("a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.seek(0)
                text = fh.read().strip()
                count_before = int(text) if text else 0
                if count_before >= cap:
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(
                            json.dumps(
                                {
                                    "ts": time.time(),
                                    "agent_key": TRACE.agent_key if TRACE else "",
                                    "action": "refused",
                                    "count": count_before,
                                    "cap": cap,
                                    "query_preview": query[:80],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    return (
                        f"WolframAlpha budget guard: cap={cap} reached (count={count_before}). "
                        "Call refused, no network request made. Use the calculator tool instead."
                    )
                count = count_before + 1
                fh.seek(0)
                fh.truncate()
                fh.write(str(count))
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

        start = time.perf_counter()
        ok = True
        try:
            result = original_direct_query(self, query)
            if str(result).startswith(
                ("Wolfram Alpha request failed", "Wolfram Alpha HTTP error", "Wolfram Alpha APPID is not configured")
            ):
                ok = False
        except Exception as exc:  # original_direct_query already catches everything internally, but just in case.
            result = f"Wolfram Alpha request failed (budget guard wrapper): {type(exc).__name__}: {exc}"
            ok = False
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "agent_key": TRACE.agent_key if TRACE else "",
                        "action": "called",
                        "count": count,
                        "cap": cap,
                        "elapsed_s": time.perf_counter() - start,
                        "ok": ok,
                        "query_preview": query[:80],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        return result

    WolframAlpha._direct_query = guarded_direct_query
    print(f"[wolfram-budget-guard] cap={cap} counter={counter_path}", flush=True)


def _install_object_source_patches() -> None:
    """Memoize pure source fetches while preserving benchmark environment state."""

    if P_OBJECT is None:
        return

    from src.tools.hotpotqa_tools.wikipedia import DocstoreExplorer
    from src.agents.LLMCompiler.configs.hotpotqa.tools import (
        DocstoreExplorer as CompilerDocstoreExplorer,
    )
    original_search = DocstoreExplorer.search
    original_asearch = DocstoreExplorer.asearch
    original_compiler_search = CompilerDocstoreExplorer.search

    def lookup_input(explorer: Any, term: Any) -> dict[str, Any]:
        return {
            "term": str(term),
            "char_limit": explorer.char_limit,
            "one_sentence": bool(explorer.one_sentence),
            "top_k_results": getattr(explorer.docstore, "top_k_results", None),
        }

    def restore(explorer: Any, payload: dict[str, Any]) -> Any:
        explorer.document = copy.deepcopy(payload.get("document"))
        return payload.get("result")

    def record(
        lookup: Any,
        elapsed: float,
        source_executed: bool,
        input_obj: Any,
        subtype: str = "docstore_search",
        source_wait_s: float = 0.0,
        source_service_s: float = 0.0,
    ) -> None:
        metadata = {
            **lookup.metadata(),
            "p_object_source_executed": source_executed,
            "p_object_source_wait_s": source_wait_s,
            "p_object_source_service_s": source_service_s,
            "source_fetch_concurrency": SOURCE_FETCH_CONCURRENCY,
            **object_summary(input_obj, "input"),
        }
        if TRACE is None:
            event = {
                "kind": "object",
                "subtype": subtype,
                "elapsed_s": elapsed,
                **metadata,
            }
        else:
            event = TRACE.event(
                "object",
                subtype,
                elapsed,
                source="DocstoreExplorer",
                **STATE.sample_metadata(),
                **metadata,
            )
        STATE.events.append(event)

    def search(explorer: Any, term: str) -> Any:
        input_obj = lookup_input(explorer, term)
        lookup = P_OBJECT.lookup(
            TRACE.task if TRACE else "hotpotqa",
            "docstore_search",
            input_obj,
            task_id=_current_task_id(),
        )
        start = time.perf_counter()
        source_executed = False
        source_wait_s = 0.0
        source_service_s = 0.0
        try:
            reuse = P_OBJECT.mode == "memoize" and (lookup.hit or P_OBJECT.wait(lookup))
            if reuse:
                def recompute() -> Any:
                    # Re-run against a deep-copied explorer, never the live one
                    # (search() mutates explorer.document as a side effect;
                    # audit runs off the critical path and must not race the
                    # main flow's own use of the same explorer object).
                    shadow = copy.deepcopy(explorer)
                    result = original_search(shadow, term)
                    return {"result": result, "document": copy.deepcopy(shadow.document)}

                P_OBJECT.audit(lookup, recompute)
                return restore(explorer, lookup.output)
            source_executed = True
            if SOURCE_FETCH_SEMAPHORE is None:
                source_start = time.perf_counter()
                result = original_search(explorer, term)
                source_service_s = time.perf_counter() - source_start
            else:
                wait_start = time.perf_counter()
                with SOURCE_FETCH_SEMAPHORE:
                    source_wait_s = time.perf_counter() - wait_start
                    source_start = time.perf_counter()
                    result = original_search(explorer, term)
                    source_service_s = time.perf_counter() - source_start
            P_OBJECT.commit(
                lookup,
                {"result": result, "document": copy.deepcopy(explorer.document)},
            )
            return result
        except Exception:
            P_OBJECT.abort(lookup)
            raise
        finally:
            record(
                lookup,
                time.perf_counter() - start,
                source_executed,
                input_obj,
                source_wait_s=source_wait_s,
                source_service_s=source_service_s,
            )

    async def asearch(explorer: Any, term: str) -> Any:
        input_obj = lookup_input(explorer, term)
        lookup = P_OBJECT.lookup(
            TRACE.task if TRACE else "hotpotqa",
            "docstore_search",
            input_obj,
            task_id=_current_task_id(),
        )
        start = time.perf_counter()
        source_executed = False
        source_wait_s = 0.0
        source_service_s = 0.0
        try:
            reuse = P_OBJECT.mode == "memoize" and (
                lookup.hit or await asyncio.to_thread(P_OBJECT.wait, lookup)
            )
            if reuse:
                return restore(explorer, lookup.output)
            source_executed = True
            if SOURCE_FETCH_SEMAPHORE is None:
                source_start = time.perf_counter()
                result = await original_asearch(explorer, term)
                source_service_s = time.perf_counter() - source_start
            else:
                wait_start = time.perf_counter()
                await asyncio.to_thread(SOURCE_FETCH_SEMAPHORE.acquire)
                source_wait_s = time.perf_counter() - wait_start
                try:
                    source_start = time.perf_counter()
                    result = await original_asearch(explorer, term)
                    source_service_s = time.perf_counter() - source_start
                finally:
                    SOURCE_FETCH_SEMAPHORE.release()
            P_OBJECT.commit(
                lookup,
                {"result": result, "document": copy.deepcopy(explorer.document)},
            )
            return result
        except Exception:
            P_OBJECT.abort(lookup)
            raise
        finally:
            record(
                lookup,
                time.perf_counter() - start,
                source_executed,
                input_obj,
                source_wait_s=source_wait_s,
                source_service_s=source_service_s,
            )

    DocstoreExplorer.search = search
    DocstoreExplorer.asearch = asearch

    def compiler_search(explorer: Any, term: str) -> Any:
        input_obj = {
            "term": str(term),
            "char_limit": explorer.char_limit,
            "one_sentence": bool(explorer.one_sentence),
            "top_k_results": getattr(explorer.docstore, "top_k_results", None),
        }
        lookup = P_OBJECT.lookup(
            TRACE.task if TRACE else "hotpotqa",
            "llmcompiler_docstore_search",
            input_obj,
            task_id=_current_task_id(),
        )
        start = time.perf_counter()
        source_executed = False
        source_wait_s = 0.0
        source_service_s = 0.0
        try:
            reuse = P_OBJECT.mode == "memoize" and (lookup.hit or P_OBJECT.wait(lookup))
            if reuse:
                def recompute() -> Any:
                    # Same reasoning as search()'s recompute: shadow-copy so
                    # the audit never mutates the live explorer.documents.
                    shadow = copy.deepcopy(explorer)
                    before = dict(shadow.documents)
                    result = original_compiler_search(shadow, term)
                    delta = {
                        key: copy.deepcopy(value)
                        for key, value in shadow.documents.items()
                        if key not in before or before[key] != value
                    }
                    return {"result": result, "documents_delta": delta}

                P_OBJECT.audit(lookup, recompute)
                explorer.documents.update(copy.deepcopy(lookup.output["documents_delta"]))
                return lookup.output["result"]
            source_executed = True
            before = dict(explorer.documents)
            if SOURCE_FETCH_SEMAPHORE is None:
                source_start = time.perf_counter()
                result = original_compiler_search(explorer, term)
                source_service_s = time.perf_counter() - source_start
            else:
                wait_start = time.perf_counter()
                with SOURCE_FETCH_SEMAPHORE:
                    source_wait_s = time.perf_counter() - wait_start
                    source_start = time.perf_counter()
                    result = original_compiler_search(explorer, term)
                    source_service_s = time.perf_counter() - source_start
            delta = {
                key: copy.deepcopy(value)
                for key, value in explorer.documents.items()
                if key not in before or before[key] != value
            }
            P_OBJECT.commit(
                lookup,
                {"result": result, "documents_delta": delta},
            )
            return result
        except Exception:
            P_OBJECT.abort(lookup)
            raise
        finally:
            record(
                lookup,
                time.perf_counter() - start,
                source_executed,
                input_obj,
                "llmcompiler_docstore_search",
                source_wait_s,
                source_service_s,
            )

    CompilerDocstoreExplorer.search = compiler_search


def _install_sample_boundary_patches() -> None:
    """Only LATS reaches HotpotWikiEnv.reset -- ReAct and LLMCompiler have no
    environment object at all, they call run_react.run_agent /
    run_llmcompiler.run_agent directly once per question (see run_react.py's
    and run_llmcompiler.py's own main()). Patch those two as well so every
    agent gets a sample boundary; each of the three patches below targets a
    disjoint entry point (one per agent), so no agent is ever double-marked.
    """
    from src.agents.LATS.hotpotqa.environment import HotpotWikiEnv

    original_reset = HotpotWikiEnv.reset

    def reset(environment: Any, question: str, answer: str) -> Any:
        STATE.begin_sample(question)
        return original_reset(environment, question, answer)

    HotpotWikiEnv.reset = reset

    import run_llmcompiler
    import run_react

    original_llmcompiler_run_agent = run_llmcompiler.run_agent
    original_react_run_agent = run_react.run_agent

    async def llmcompiler_run_agent(
        args: Any, agent: Any, question: Any, label: Any = None, evaluator: Any = None, finish: Any = None
    ) -> Any:
        STATE.begin_sample(question)
        return await original_llmcompiler_run_agent(
            args, agent, question, label=label, evaluator=evaluator, finish=finish
        )

    def react_run_agent(
        args: Any, agent: Any, messages: Any, label: Any = None, evaluator: Any = None, query: Any = None
    ) -> Any:
        STATE.begin_sample(query if query else _last_human_message(messages))
        return original_react_run_agent(
            args, agent, messages, label=label, evaluator=evaluator, query=query
        )

    # run_llmcompiler.py/run_react.py's own main() calls run_agent(...) as a
    # bare module-global lookup at call time, so overwriting the module
    # attribute (not e.g. a bound method) is what agent_bench's already-
    # imported `from run_llmcompiler import main` / `from run_react import
    # main` actually end up calling.
    run_llmcompiler.run_agent = llmcompiler_run_agent
    run_react.run_agent = react_run_agent


def _install_lats_graph_patches() -> None:
    import importlib

    node_seq = {"value": 0}
    for module_name in (
        "src.agents.LATS.hotpotqa.search",
        "src.agents.LATS.webshop.search",
        "src.agents.LATS.math.search",
        "src.agents.LATS.humaneval.search",
    ):
        module = importlib.import_module(module_name)
        node_cls = module.Node
        original_init = node_cls.__init__

        def init(self, *args: Any, __original=original_init, __module=module_name, **kwargs: Any) -> None:
            __original(self, *args, **kwargs)
            node_seq["value"] += 1
            node_id = f"lats_node:{node_seq['value']}"
            self._trace_node_id = node_id
            parent = getattr(self, "parent", None)
            parent_id = getattr(parent, "_trace_node_id", "") if parent is not None else ""
            if TRACE is not None:
                STATE.events.append(
                    TRACE.event(
                        "control",
                        "dag_node",
                        0.0,
                        node_id=node_id,
                        parent_id=parent_id,
                        dependency_node_ids=[parent_id] if parent_id else [],
                        dependency_count=1 if parent_id else 0,
                        branch_depth=int(getattr(self, "depth", 0) or 0),
                        source_module=__module,
                    )
                )

        node_cls.__init__ = init


def _write_row(
    args: argparse.Namespace,
    elapsed: float,
    status: str,
    error: str | None,
    benchmark_result: dict[str, Any] | None,
) -> None:
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    p_object_events = [event for event in STATE.events if event.get("p_object_eligible") is True]
    quality = dict(benchmark_result or {})
    quality_samples = int(quality.get("quality_samples", 0) or 0)
    quality_pass_count = int(quality.get("quality_pass_count", 0) or 0)
    quality_score_sum = float(quality.get("quality_score_sum", 0.0) or 0.0)
    row = {
        "agent_key": args.agent,
        "backend": args.backend_label,
        "config": args.config,
        "model": args.model_label,
        "samples": args.samples_label,
        "experiment_run": args.experiment_run,
        "status": status,
        "elapsed_s": elapsed,
        "llm_calls": STATE.llm_calls,
        "llm_stream_calls": STATE.llm_stream_calls,
        "llm_invoke_calls": STATE.llm_invoke_calls,
        "llm_async_calls": STATE.llm_async_calls,
        "tool_calls_all": STATE.tool_calls,
        "external_tool_calls": STATE.external_tool_calls,
        "finish_or_reset_tool_calls": STATE.finish_tool_calls,
        "llm_time_s": STATE.llm_time_s,
        "tool_time_s": STATE.tool_time_s,
        "prompt_tokens": STATE.prompt_tokens,
        "completion_tokens": STATE.completion_tokens,
        "cached_prompt_tokens": STATE.cached_prompt_tokens,
        "p_object_mode": args.p_object_mode,
        "p_object_eligible_calls": len(p_object_events),
        "p_object_hits": sum(event.get("p_object_hit") is True for event in p_object_events),
        "p_object_pending_matches": sum(
            event.get("p_object_pending_match") is True for event in p_object_events
        ),
        "p_object_reused_calls": sum(
            event.get("p_object_reused") is True for event in p_object_events
        ),
        "p_object_source_executions": sum(
            event.get("p_object_source_executed") is True for event in p_object_events
        ),
        "source_fetch_concurrency": SOURCE_FETCH_CONCURRENCY,
        "p_object_lookup_ms": sum(float(event.get("p_object_lookup_ns", 0) or 0) for event in p_object_events)
        / 1.0e6,
        "p_object_wait_ms": sum(float(event.get("p_object_wait_ns", 0) or 0) for event in p_object_events)
        / 1.0e6,
        "canonical_prefix_mode": args.canonical_prefix_mode,
        "canonical_prefix_calls": STATE.canonical_prefix_calls,
        "canonical_prefix_applied_calls": STATE.canonical_prefix_applied_calls,
        "canonical_prefix_active_objects": STATE.canonical_prefix_active_objects,
        "canonical_prefix_replacements": STATE.canonical_prefix_replacements,
        "canonical_prefix_fallback_calls": STATE.canonical_prefix_fallback_calls,
        "llm_error_calls": STATE.llm_error_calls,
        "quality_samples": quality_samples,
        "quality_pass_count": quality_pass_count,
        "quality_accuracy": quality_pass_count / quality_samples if quality_samples else "",
        "quality_score_sum": quality_score_sum,
        "quality_score_mean": quality_score_sum / quality_samples if quality_samples else "",
        "quality_latency_sum_s": float(quality.get("quality_latency_sum_s", 0.0) or 0.0),
        "error": error or "",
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

    events_path = output_path.with_suffix(".events.jsonl")
    with events_path.open("a", encoding="utf-8") as f:
        for event in STATE.events:
            event = {
                "agent_key": args.agent,
                "experiment_run": args.experiment_run,
                "samples": args.samples_label,
                **event,
            }
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


def main() -> int:
    global CANONICAL_PREFIX, P_OBJECT, REPLAY_OUTPUT, REQUEST_SEED_BASE
    global SOURCE_FETCH_CONCURRENCY, SOURCE_FETCH_SEMAPHORE, TRACE

    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--backend-label", default="B1_vLLM")
    parser.add_argument("--model-label", default="")
    parser.add_argument("--samples-label", default="")
    parser.add_argument("--experiment-run", type=int, default=1)
    parser.add_argument("--p-object-mode", choices=["off", "observe", "memoize"], default="off")
    parser.add_argument(
        "--canonical-prefix-mode",
        choices=["off", "control", "canonical"],
        default="off",
    )
    parser.add_argument("--replay-output", default="")
    parser.add_argument("--request-seed-base", type=int, default=-1)
    parser.add_argument("--sample-start", type=int, default=-1)
    parser.add_argument("--benchmark-trace-output", default="")
    parser.add_argument("--source-fetch-concurrency", type=int, default=0)
    parser.add_argument("--print-log", action="store_true")
    args = parser.parse_args()

    TRACE = EventBuilder(args.agent, args.backend_label)
    REPLAY_OUTPUT = Path(args.replay_output) if args.replay_output else None
    REQUEST_SEED_BASE = args.request_seed_base if args.request_seed_base >= 0 else None
    SOURCE_FETCH_CONCURRENCY = max(0, args.source_fetch_concurrency)
    SOURCE_FETCH_SEMAPHORE = (
        threading.Semaphore(SOURCE_FETCH_CONCURRENCY)
        if SOURCE_FETCH_CONCURRENCY > 0
        else None
    )
    CANONICAL_PREFIX = CanonicalPrefixRuntime(args.canonical_prefix_mode)
    if args.p_object_mode != "off":
        from oit.runtime import OITRuntime

        P_OBJECT = OITRuntime(args.p_object_mode)

    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    os.environ.setdefault("LANGSMITH_TRACING", "false")

    _install_wikipedia_user_agent_patch()
    _install_llm_patches()
    _install_t0_session_header_patch()
    _install_tool_patches()
    _install_wolfram_budget_guard()
    _install_sample_boundary_patches()
    _install_object_source_patches()
    _install_lats_graph_patches()

    import agent_bench

    bench_args = argparse.Namespace(agent=args.agent, config=args.config, print_log=args.print_log)
    cli_overrides: dict[str, Any] = {"print_log": args.print_log}
    if args.sample_start >= 0:
        cli_overrides["sample_start"] = args.sample_start
    if args.benchmark_trace_output:
        cli_overrides.update(
            {"save_trace": True, "trace_path": args.benchmark_trace_output}
        )
    start = time.perf_counter()
    status = "ok"
    error = None
    benchmark_result: dict[str, Any] | None = None
    try:
        benchmark_result = agent_bench.main(
            bench_args,
            cli_overrides=cli_overrides,
        )
    except SystemExit as exc:
        status = f"system_exit_{exc.code}"
        error = str(exc)
    except Exception as exc:  # keep partial counters for debugging failed official runs
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if P_OBJECT is not None:
            print(f"[p_object] audit_stats={P_OBJECT.audit_stats()}")
        _write_row(args, time.perf_counter() - start, status, error, benchmark_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
