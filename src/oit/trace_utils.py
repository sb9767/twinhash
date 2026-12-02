#!/usr/bin/env python3
"""Shared trace helpers for OIT harness probes."""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

SCHEMA_VERSION = "agentbench_object_trace_v1"


def split_agent_key(agent_key: str) -> tuple[str, str]:
    parts = agent_key.split("_", 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def stable_serialize(value: Any, max_depth: int = 5) -> str:
    def convert(obj: Any, depth: int) -> Any:
        if depth > max_depth:
            return repr(obj)
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, bytes):
            return obj.decode("utf-8", errors="replace")
        if isinstance(obj, (list, tuple)):
            return [convert(item, depth + 1) for item in obj]
        if isinstance(obj, dict):
            return {str(k): convert(v, depth + 1) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
        content = getattr(obj, "content", None)
        if content is not None:
            return {
                "type": type(obj).__name__,
                "content": convert(content, depth + 1),
                "name": getattr(obj, "name", None),
            }
        return repr(obj)

    return json.dumps(convert(value, 0), sort_keys=True, ensure_ascii=False, default=str)


def object_summary(value: Any, role: str) -> dict[str, Any]:
    text = stable_serialize(value)
    raw = text.encode("utf-8", errors="replace")
    compact = re.sub(r"\s+", " ", text).strip()
    return {
        f"{role}_digest": hashlib.blake2b(raw, digest_size=16).hexdigest(),
        f"{role}_bytes": len(raw),
        f"{role}_chars": len(text),
        f"{role}_token_est": max(1, len(text) // 4) if text else 0,
        f"{role}_preview": compact[:160],
    }


def flatten_text(value: Any, max_depth: int = 6) -> str:
    def collect(obj: Any, depth: int) -> list[str]:
        if depth > max_depth or obj is None:
            return []
        if isinstance(obj, str):
            return [obj]
        if isinstance(obj, bytes):
            return [obj.decode("utf-8", errors="replace")]
        if isinstance(obj, (bool, int, float)):
            return [str(obj)]
        if isinstance(obj, dict):
            return [part for item in obj.values() for part in collect(item, depth + 1)]
        if isinstance(obj, (list, tuple)):
            return [part for item in obj for part in collect(item, depth + 1)]
        content = getattr(obj, "content", None)
        if content is not None:
            return collect(content, depth + 1)
        return [str(obj)]

    return "\n".join(collect(value, 0))


def message_components(value: Any) -> list[dict[str, Any]]:
    items = list(value) if isinstance(value, (list, tuple)) else [value]
    components: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if isinstance(item, dict):
            role = str(item.get("role", item.get("type", "dict")))
            content = item.get("content", item)
        else:
            role = str(getattr(item, "type", type(item).__name__))
            content = getattr(item, "content", item)
        summary = object_summary(content, "content")
        components.append(
            {
                "index": index,
                "role": role,
                "digest": summary["content_digest"],
                "bytes": summary["content_bytes"],
                "token_est": summary["content_token_est"],
            }
        )
    return components


def openai_messages(value: Any) -> list[dict[str, Any]]:
    items = list(value) if isinstance(value, (list, tuple)) else [value]
    messages: list[dict[str, Any]] = []
    role_map = {
        "human": "user",
        "humanmessage": "user",
        "ai": "assistant",
        "aimessage": "assistant",
        "systemmessage": "system",
        "toolmessage": "tool",
    }
    for item in items:
        if isinstance(item, dict):
            role = str(item.get("role", item.get("type", "user"))).lower()
            content = item.get("content", "")
            name = item.get("name")
        else:
            role = str(getattr(item, "type", type(item).__name__)).lower()
            content = getattr(item, "content", item)
            name = getattr(item, "name", None)
        message = {
            "role": role_map.get(role, role if role in {"system", "user", "assistant", "tool"} else "user"),
            "content": json.loads(stable_serialize(content)),
        }
        if name:
            message["name"] = str(name)
        messages.append(message)
    return messages


def usage_details(message: Any) -> tuple[int, int, int]:
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        input_details = usage.get("input_token_details") or {}
        return (
            int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0),
            int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0),
            int(input_details.get("cache_read", input_details.get("cached_tokens", 0)) or 0),
        )
    meta = getattr(message, "response_metadata", None)
    if isinstance(meta, dict):
        token_usage = meta.get("token_usage") or {}
        prompt_details = token_usage.get("prompt_tokens_details") or {}
        return (
            int(token_usage.get("prompt_tokens", 0) or 0),
            int(token_usage.get("completion_tokens", 0) or 0),
            int(prompt_details.get("cached_tokens", 0) or 0),
        )
    return 0, 0, 0


def usage_tokens(message: Any) -> tuple[int, int]:
    prompt_tokens, completion_tokens, _ = usage_details(message)
    return prompt_tokens, completion_tokens


class EventBuilder:
    def __init__(self, agent_key: str, backend: str) -> None:
        self.agent_key = agent_key
        self.policy, self.task = split_agent_key(agent_key)
        self.backend = backend
        self.start = time.perf_counter()
        self.seq = 0

    def event(self, kind: str, subtype: str, elapsed_s: float, **fields: Any) -> dict[str, Any]:
        self.seq += 1
        end_offset_s = time.perf_counter() - self.start
        return {
            "schema_version": SCHEMA_VERSION,
            "request_id": self.agent_key,
            "agent_key": self.agent_key,
            "policy": self.policy,
            "task": self.task,
            "backend": self.backend,
            "event_id": self.seq,
            "kind": kind,
            "subtype": subtype,
            "start_offset_s": max(0.0, end_offset_s - elapsed_s),
            "end_offset_s": end_offset_s,
            "elapsed_s": elapsed_s,
            **fields,
        }
