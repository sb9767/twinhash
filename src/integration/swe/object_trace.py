#!/usr/bin/env python3
"""agentbench_object_trace_v1 event writer for the SWE-bench tool-track.

Schema and digest convention are ported (not imported -- this module stays
self-contained, duplicating the logic rather than importing oit.trace_utils)
from AgentBench's own scripts/trace_utils.py::EventBuilder / object_summary().
Same envelope, same blake2b16 content-hash convention, so a trace produced
here is byte-for-byte schema-compatible with the existing AgentBench/tau/
AgentFlow traces, and can be read by the same loaders without modification.

Only the fields those loaders (and the M1 tool-share / M2 dup-rate figures)
actually read are populated deliberately; backend-specific extras from the
OIT runtime (p_object_*, canonical_prefix_*) are not applicable here and are
omitted.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "agentbench_object_trace_v1"


def canonical_json(value: Any) -> str:
    """Order-independent serialization, used only for digest inputs (not the file line)."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def digest_summary(text: str, role: str) -> dict[str, Any]:
    """{role}_digest/_bytes/_chars/_token_est/_preview -- mirrors trace_utils.object_summary()."""
    raw = text.encode("utf-8", errors="replace")
    compact = re.sub(r"\s+", " ", text).strip()
    return {
        f"{role}_digest": hashlib.blake2b(raw, digest_size=16).hexdigest(),
        f"{role}_bytes": len(raw),
        f"{role}_chars": len(text),
        f"{role}_token_est": max(1, len(text) // 4) if text else 0,
        f"{role}_preview": compact[:160],
    }


def _content_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return canonical_json(content)


def _message_view(message: dict) -> dict:
    # Drop "extra" before hashing/logging the prompt: it carries the raw provider
    # response object and wall-clock timestamps, which would make the digest
    # non-deterministic across otherwise-identical turns.
    return {k: v for k, v in message.items() if k != "extra"}


class ObjectTraceWriter:
    """One instance per SWE-bench episode (agent_key). Call log_tool()/log_llm() from
    the instrumentation hook points; each call appends one JSONL line immediately.

    Thread-safe (Lock-protected) for in-process concurrent use. NOT cross-process safe
    -- if multiple OS processes append to the same trace_path concurrently, interleaved
    writes can corrupt lines. A sequential campaign launcher (one SWE-bench instance
    process at a time) doesn't hit this; parallel batch runs would need per-process
    trace files instead.
    """

    def __init__(self, path: Path | str, agent_key: str, backend: str, sample_key: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.agent_key = agent_key
        policy, _, task = agent_key.partition("_")  # same first-"_"-split convention as
        self.policy = policy  # trace_utils.split_agent_key()
        self.task = task
        self.backend = backend
        self.sample_key = sample_key or task
        self._start = time.perf_counter()
        self._seq = 0
        self._lock = threading.Lock()

    def _write_event(self, kind: str, subtype: str, elapsed_s: float, **fields: Any) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            end_offset_s = time.perf_counter() - self._start
            event: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "request_id": self.agent_key,
                "agent_key": self.agent_key,
                "policy": self.policy,
                "task": self.task,
                "backend": self.backend,
                "event_id": self._seq,
                "kind": kind,
                "subtype": subtype,
                "start_offset_s": max(0.0, end_offset_s - elapsed_s),
                "end_offset_s": end_offset_s,
                "elapsed_s": elapsed_s,
                **fields,
            }
            # Natural (insertion-order) field order in the file, matching the existing
            # *.events.jsonl style (only digest computation uses sort_keys, see above).
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            return event

    def log_tool(
        self,
        *,
        command: str,
        output_text: str,
        elapsed_s: float,
        returncode: int | None,
        exception_info: str,
        is_finish: bool,
    ) -> dict[str, Any]:
        """One bash tool call. mini-swe-agent's SWE-bench config has a single "bash"
        tool -- file view/edit/test all happen *as* bash commands (cat/sed/pytest/...),
        so wrapping this one call site covers all of them (see instrumented_agent.py).
        """
        fields: dict[str, Any] = {
            "name": "bash",
            "source": "minisweagent.environments.execute",
            "is_external_tool": True,
            "is_finish_or_reset": is_finish,
            "sample_index": 0,
            "sample_key": self.sample_key,
            "returncode": returncode,
            "exception_info": exception_info or "",
            **digest_summary(command, "input"),
            **digest_summary(output_text, "output"),
        }
        return self._write_event("tool", "bash", elapsed_s, **fields)

    def log_llm(
        self,
        *,
        prompt_messages: list[dict],
        response_message: dict,
        elapsed_s: float,
        usage: dict,
    ) -> dict[str, Any]:
        prompt_text = canonical_json([_message_view(m) for m in prompt_messages])
        response_text = canonical_json(_message_view(response_message))
        components = []
        for i, m in enumerate(prompt_messages):
            content_summary = digest_summary(_content_text(m), "content")
            components.append(
                {
                    "index": i,
                    "role": str(m.get("role", "")),
                    "digest": content_summary["content_digest"],
                    "bytes": content_summary["content_bytes"],
                    "token_est": content_summary["content_token_est"],
                }
            )
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get(
            "cache_read_input_tokens"
        ) or 0
        fields: dict[str, Any] = {
            "usage_prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "usage_completion_tokens": int(usage.get("completion_tokens") or 0),
            "usage_cached_prompt_tokens": int(cached),
            "call_site": "minisweagent.agents.default.DefaultAgent.query",
            "request_params": {},
            "sample_index": 0,
            "sample_key": self.sample_key,
            "prompt_components": components,
            **digest_summary(prompt_text, "prompt"),
            **digest_summary(response_text, "response"),
        }
        return self._write_event("llm", "toolcall", elapsed_s, **fields)
