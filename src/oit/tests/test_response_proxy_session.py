#!/usr/bin/env python3
"""response_proxy.py's optional session-scoped cache key. The paper's IV-D
rule is that an LLM-response hit must stay within its serving session; the
original proxy's cache_key had no notion of session at all, so every T0 hit
in the tau-bench live runs crossed sessions. This module's cache_key gains
an optional session_id: folded into the key only when present, so a caller
that never sets the X-TwinHash-Session header gets exactly the original
behavior.

No server: imports response_proxy (module-level code just defines
constants/classes/functions -- MODE_ON etc. read env vars, STORE is an
empty in-memory CacheStore -- no socket is opened until main() runs, which
this file never calls) and, for the byte-identity check, loads the real
original proxy from fixtures/original_response_proxy.py by file path
(importlib.util.spec_from_file_location) since that fixture isn't part of
any installable package.
"""
from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

from oit import response_proxy as NEW

ORIGINAL_PROXY_PATH = Path(__file__).resolve().parent / "fixtures" / "original_response_proxy.py"


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ORIGINAL = _load("original_response_proxy_for_test", ORIGINAL_PROXY_PATH)


class FakeHeaders(dict):
    """Minimal stand-in for http.client.HTTPMessage's case-insensitive .get()
    (BaseHTTPRequestHandler.headers is one of these for a real request)."""

    def get(self, key, default=None):  # noqa: D102
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


PAYLOAD = {
    "model": "qwen3-14b",
    "messages": [{"role": "user", "content": "hi"}],
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 512,
    "stop": None,
}


class CacheKeySessionTest(unittest.TestCase):
    def test_no_session_is_byte_identical_to_the_original_cache_key(self) -> None:
        self.assertEqual(NEW.cache_key(PAYLOAD), ORIGINAL.cache_key(PAYLOAD))
        self.assertEqual(NEW.cache_key(PAYLOAD, None), ORIGINAL.cache_key(PAYLOAD))

    def test_default_call_shape_matches_the_original_signature(self) -> None:
        # The original's cache_key(payload) takes exactly one argument; the
        # new one must still work when called that way (session optional).
        self.assertEqual(NEW.cache_key(PAYLOAD), NEW.cache_key(PAYLOAD, None))

    def test_same_session_same_key(self) -> None:
        a = NEW.cache_key(PAYLOAD, "task0-abc")
        b = NEW.cache_key(PAYLOAD, "task0-abc")
        self.assertEqual(a, b)

    def test_different_session_different_key(self) -> None:
        a = NEW.cache_key(PAYLOAD, "task0-abc")
        b = NEW.cache_key(PAYLOAD, "task1-xyz")
        self.assertNotEqual(a, b)

    def test_session_key_differs_from_the_no_session_key(self) -> None:
        no_session = NEW.cache_key(PAYLOAD)
        with_session = NEW.cache_key(PAYLOAD, "task0-abc")
        self.assertNotEqual(no_session, with_session)

    def test_different_messages_still_differ_regardless_of_session(self) -> None:
        other_payload = dict(PAYLOAD, messages=[{"role": "user", "content": "bye"}])
        self.assertNotEqual(
            NEW.cache_key(PAYLOAD, "task0-abc"), NEW.cache_key(other_payload, "task0-abc")
        )


class SessionIdOfTest(unittest.TestCase):
    def test_reads_the_configured_header(self) -> None:
        headers = FakeHeaders({"X-TwinHash-Session": "task0-abc"})
        self.assertEqual(NEW.session_id_of(headers), "task0-abc")

    def test_case_insensitive_like_a_real_http_header(self) -> None:
        headers = FakeHeaders({"x-twinhash-session": "task0-abc"})
        self.assertEqual(NEW.session_id_of(headers), "task0-abc")

    def test_missing_header_is_none(self) -> None:
        self.assertIsNone(NEW.session_id_of(FakeHeaders({})))


class UnrelatedBehaviorUnchangedTest(unittest.TestCase):
    """Stream-form hit guard / livelock breaker / everything else: spot-check
    that the new copy's other knobs are untouched (same values, same class
    shape) -- the fix is scoped to cache_key/session_id_of only."""

    def test_key_fields_unchanged(self) -> None:
        self.assertEqual(NEW.KEY_FIELDS, ORIGINAL.KEY_FIELDS)

    def test_livelock_breaker_constants_unchanged(self) -> None:
        self.assertEqual(NEW.CacheStore.LIVELOCK_WINDOW_S, ORIGINAL.CacheStore.LIVELOCK_WINDOW_S)
        self.assertEqual(NEW.CacheStore.LIVELOCK_HIT_MAX, ORIGINAL.CacheStore.LIVELOCK_HIT_MAX)

    def test_stream_form_hit_guard_rejects_a_shape_mismatch(self) -> None:
        store = NEW.CacheStore()
        store.put("k", (200, [], b"non-stream body", False))  # is_stream=False
        cached, force_fresh = store.get_with_guard("k", want_stream=True)
        self.assertIsNone(cached)
        self.assertFalse(force_fresh)

    def test_stream_form_hit_guard_serves_a_shape_match(self) -> None:
        store = NEW.CacheStore()
        store.put("k", (200, [], b"data: x\n\n", True))  # is_stream=True
        cached, force_fresh = store.get_with_guard("k", want_stream=True)
        self.assertIsNotNone(cached)
        self.assertFalse(force_fresh)


if __name__ == "__main__":
    unittest.main()
