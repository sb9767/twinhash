#!/usr/bin/env python3
"""E9 T0 response cache proxy.

Receives OpenAI-compatible endpoints (/v1/*) on :8020 (default) and forwards
them as-is to :8010 (SGLang, default). An experimental proxy to see whether
caching can absorb the duplicate-call pattern where LATS requests the same
messages "simultaneously" n_generate_sample times (e.g. 5) with seed-varied
calls.

Mode: environment variable T0_CACHE=off|on (default off).
  off: a pure reverse proxy -- forwards every call as-is, no cache logic.
  on : builds a sha256 cache key from only (model, messages, temperature,
       top_p, max_tokens, stop) and reuses the response of a previous call
       that has "already fully completed." seed/request_id and other fields
       are excluded from the key (automatically, since it's an allowlist).

  Important: concurrent requests sharing the same key do NOT wait on each
  other -- each calls the real upstream on its own (no coalescing). The
  first version coalesced in-flight requests sharing a key, the same way
  OITRuntime (runtime.py) does, but measurement showed this design drove
  LATS into an infinite loop:
    - LATS's n_generate_sample=5 fan-out (_aget_samples_core, asyncio.gather)
      calls the same messages/temperature/stop "simultaneously" 5 times
      specifically to get 5 independent probability samples at
      temperature=1.0 -- an identical request body does not mean semantic
      duplication; the whole point is that those 5 results must differ from
      each other.
    - Concurrent coalescing collapses all 5 into one real sample. LATS dedups
      those 5 by (thought, action) text (src/agents/LATS/hotpotqa/
      search.py:430-448); when the collapsed sample is unparseable,
      candidates become 0, and the retry loop above it
      `while not new_states: new_states = self._generate_new_states(node, 5)`
      (same file, lines 568-571, with no retry limit besides the tree-depth
      condition) can never finish because the cache keeps returning the
      exact same result every time.
    - Measurement (E9's first attempt): the cache arm died on a 3600s
      timeout (rc124); of proxy_log.jsonl's 851,428 lines, only 18 unique
      keys existed, and one single key accounted for 851,375 lines
      (99.99%) -- after the first real call, every subsequent request was a
      sub-ms cache hit, so the GPU sat idle (not because requests were
      refused, but because they kept hitting the local cache). The other 17
      keys showed the normal "1 miss + 4 coalesced_hit" pattern.
  So coalescing was removed: diversity within one concurrent fan-out is
  always preserved, and the cache only applies later, when a genuinely
  identical prompt really does come back again (e.g. MCTS revisiting the
  same node later, or a retry loop calling a prompt that was already
  successfully cached before).

Streaming (stream:true) support: agents that call with stream:true, like
LLMCompiler/ReAct/Reflexion, used to be unconditionally excluded by
is_cacheable() and got none of T0's reuse (offline analysis showed these
agents were missing 8-26% of the reuse available from their own sequential
repeats). Streaming requests are now cacheable too:
  - MISS: requests the upstream with stream:true, forwards the received SSE
    bytes to the client without delay while simultaneously buffering them
    (forward_upstream_stream). Once the stream ends, the whole buffer (the
    original SSE bytes verbatim, no reassembly) is stored as the completed
    response.
  - HIT: replays the stored SSE bytes as-is -- no real upstream call (saves
    decode).
  - cache_key never included stream in KEY_FIELDS, so it is the same
    regardless of stream (a stream and a non-stream request for the same
    prompt share one key). The stored entry does carry a tag for "was this
    stored as a stream," though, so that if the request's stream flag
    disagrees with the stored entry's shape, it is treated as a miss rather
    than a hit -- serving a mismatched shape would break the client (see
    CacheStore).
  - No single-flight / no coalescing / the livelock breaker (below,
    CacheStore) apply identically to streaming hits/misses.

Environment variables:
  T0_CACHE           off|on (default off)
  T0_LISTEN_HOST     host the proxy binds to (default 127.0.0.1)
  T0_LISTEN_PORT     proxy port (default 8020)
  T0_UPSTREAM_BASE   the real backend base URL to forward to
                      (default http://127.0.0.1:8010)
  T0_LOG_PATH        per-call jsonl log path
                      (default results/raw/e9_t0_response_cache/proxy_log.jsonl)

Every call leaves one JSON line in T0_LOG_PATH:
  cacheable    - whether the request is structurally cacheable (regardless
                 of mode: POST .../completions with a JSON body containing
                 messages -- stream doesn't matter, streaming is included
                 too)
  cache_result - disabled (mode off) | not_cacheable (mode on but
                 structurally excluded) | hit | miss | miss_error |
                 livelock_break
plus elapsed_ms/upstream_elapsed_ms/response_bytes/status etc.
hit rate = count(cache_result == hit) / count(cacheable=True).

Dependencies: standard library only (http.server/urllib) -- runs under any
python3.

cache_key only ever covered (model, messages, temperature, top_p,
max_tokens, stop) -- no notion of session -- which breaks the paper's IV-D
rule (an LLM-response hit must stay within its serving session; the key
deliberately omits the seed to catch search repeats, so without a session
boundary independent sessions would share one random sample). Evidence:
measured session-scope data from the tau-bench live runs showed every T0 hit
crossing sessions (airline: 50/50 hits were the user-simulator's identical
warm-up request repeating across tasks; retail: 77 hits, 50 warm-up + 27
other-task, 0 within the serving session itself).

Fixed here with an OPTIONAL session id, read from a request header
(default "X-TwinHash-Session") and folded into the key only when present: a
caller that sets the header gets IV-D-correct, session-scoped caching; a
caller that never sets it (any client unaware of this header, or the
original, unmodified proxy) gets byte-identical keys and behavior to the
original -- this mode does NOT enforce IV-D, exactly as before. See
tau_probe.py (src/integration/) for the one caller that sets it today.
Stream-form hit guard, livelock breaker, and everything else below are
unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

# src/oit/response_proxy.py -> parents[0]=src/oit, parents[1]=src, parents[2]=repo root.
# Computed locally (not imported from experiments/common/paths.py) because
# src/ code must not import from experiments/.
ROOT = Path(__file__).resolve().parents[2]

KEY_FIELDS = ("model", "messages", "temperature", "top_p", "max_tokens", "stop")

# Optional per-session scoping (see module docstring). A request without
# this header keys exactly like the original proxy.
SESSION_HEADER = "X-TwinHash-Session"

# One completed response stored in the cache = (status, headers, body, is_stream).
# is_stream tags whether body is raw SSE stream bytes (True) or a completed
# JSON body (False).
CacheEntry = tuple[int, list[tuple[str, str]], bytes, bool]

# Max bytes one readline() call may consume while relaying SSE -- a safety
# valve so an abnormal upstream that keeps writing without a newline can't
# grow memory without bound (a normal SSE line is far shorter).
STREAM_READLINE_CAP = 1 << 20  # 1 MiB

# Hop-by-hop headers (plus host) that must not be copied verbatim in either
# direction. content-length is recomputed and re-attached based on the byte
# count we actually send.
STRIP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-length", "host",
    # send_response() already attaches the proxy's own Server/Date
    # automatically, so copying the upstream response's Server/Date too
    # would duplicate those headers.
    "server", "date",
}


def env_on(name: str, default: str = "off") -> bool:
    return os.environ.get(name, default).strip().lower() == "on"


MODE_ON = env_on("T0_CACHE")
UPSTREAM_BASE = os.environ.get("T0_UPSTREAM_BASE", "http://127.0.0.1:8010").rstrip("/")
LOG_PATH = Path(
    os.environ.get("T0_LOG_PATH", str(ROOT / "results" / "raw" / "e9_t0_response_cache" / "proxy_log.jsonl"))
)
LISTEN_HOST = os.environ.get("T0_LISTEN_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("T0_LISTEN_PORT", "8020"))

_log_lock = threading.Lock()
_log_file = None  # opened in main()


# Request-body recording for trace replay (T0_RECORD_BODIES=path). Unset by
# default -> fully inert.
RECORD_PATH = os.environ.get("T0_RECORD_BODIES", "")
_record_file = None
_record_lock = threading.Lock()
_record_seq = [0]


def record_body(method: str, path: str, body: bytes, t_arrival: float, t_done: float,
                cacheable: bool, key: str, upstream_ms, resp_bytes: int, status: int = 0) -> None:
    """Records the original request bodies in order, so a replay harness can
    reproduce the same workload."""
    global _record_file
    if not RECORD_PATH:
        return
    with _record_lock:
        if _record_file is None:
            Path(RECORD_PATH).parent.mkdir(parents=True, exist_ok=True)
            _record_file = open(RECORD_PATH, "a", encoding="utf-8")
        _record_seq[0] += 1
        rec = {
            "seq": _record_seq[0], "t_arrival": t_arrival, "t_done": t_done,
            "method": method, "path": path, "cacheable": cacheable, "key_sha256": key,
            "upstream_elapsed_ms": upstream_ms, "response_bytes": resp_bytes, "status": status,
            "body": body.decode("utf-8", errors="replace") if body else "",
        }
        _record_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
        _record_file.flush()


def log_call(record: dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False)
    with _log_lock:
        if _log_file is not None:
            _log_file.write(line + "\n")
            _log_file.flush()


class CacheStore:
    """Caches only completed responses -- in-flight requests never wait on
    each other.

    (See the module docstring for why there is no coalescing: coalescing
    LATS's concurrent fan-out destroys sample diversity and the retry loop
    spins forever.)
    """

    # Livelock breaker (added after a joint LATS-HotpotQA run measured the
    # failure): when an agent falls into a "response fails to parse -> retry
    # with the same prompt" loop, a temp>0 resample is the escape route, but
    # the cache froze the loop by serving the same completed response about
    # 134 times per second (481,341 hits on one key against a 3600s
    # timeout). Once hits on the same key exceed LIVELOCK_HIT_MAX within the
    # last LIVELOCK_WINDOW_S seconds, this forces a fresh decode (forwarded
    # to the upstream) and replaces the stored entry with the new response.
    # A normal run's per-key burst stays at roughly 15 hits or fewer
    # (measured on AFlow's ScEnsemble/width smoke runs), so this threshold
    # never fires on a healthy arm -- it is recorded as "livelock_break" in
    # cache_result so it stays auditable.
    LIVELOCK_WINDOW_S = float(os.environ.get("T0_LIVELOCK_WINDOW_S", 60.0))
    LIVELOCK_HIT_MAX = int(os.environ.get("T0_LIVELOCK_HIT_MAX", 25))  # experiment knob (default behavior unchanged)

    # cache_key has no stream flag (see KEY_FIELDS), so a stream and a
    # non-stream request for the same prompt share one key. Without
    # CacheEntry's is_stream tag, a stream request could be wrongly served a
    # non-stream stored entry (or vice versa) and break the client --
    # get_with_guard rejects the hit and falls through to a plain miss
    # whenever the request's stream flag disagrees with the stored entry's
    # tag.

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, CacheEntry] = {}
        self._hit_times: dict[str, list[float]] = {}

    def get(self, key: str) -> CacheEntry | None:
        with self._lock:
            return self._cache.get(key)

    def get_with_guard(self, key: str, want_stream: bool) -> tuple[CacheEntry | None, bool]:
        """(cached, force_fresh). A plain (None, False) -- i.e. falls through
        to a miss, for a reason unrelated to the livelock breaker
        (force_fresh stays False) -- whenever there is no stored entry, or
        its stream tag disagrees with want_stream (a shape mismatch).
        Serving a shape-matched hit records a timestamp, and when the hit
        count within the recent window exceeds the threshold, returns
        (None, True) to force a fresh decode instead."""
        now = time.time()
        with self._lock:
            cached = self._cache.get(key)
            if cached is None or cached[3] != want_stream:
                return None, False
            times = self._hit_times.setdefault(key, [])
            cutoff = now - self.LIVELOCK_WINDOW_S
            while times and times[0] < cutoff:
                times.pop(0)
            if len(times) >= self.LIVELOCK_HIT_MAX:
                times.clear()  # reset the counter after breaking (recount from the new response)
                return None, True
            times.append(now)
            return cached, False

    def put(self, key: str, response: CacheEntry) -> None:
        with self._lock:
            self._cache[key] = response


STORE = CacheStore()


def resolve_cached(
    store: CacheStore,
    key: str,
    want_stream: bool,
    do_forward: Callable[[], tuple[Any, bool, float]],
) -> tuple[Any, str, float | None]:
    """Reuses a completed, stored response as-is (hit) when one exists and
    its shape matches want_stream; otherwise actually calls the upstream
    (miss/miss_error). Concurrent requests that arrive with the same key
    never wait on each other -- each runs its own do_forward() -- so the
    diversity of a call that needs "several independent samples at once,"
    like LATS's n_generate_sample fan-out, is never broken. do_forward()
    must return a (status, headers, body) 3-tuple (the stream tag is
    attached to/stripped from the CacheEntry here -- the caller doesn't need
    to care)."""
    cached, force_fresh = store.get_with_guard(key, want_stream)
    if cached is not None:
        status, headers, body, _is_stream = cached
        return (status, headers, body), "hit", None
    response, ok, upstream_ms = do_forward()
    if ok:
        status, headers, body = response
        store.put(key, (status, headers, body, want_stream))  # force_fresh replaces it with a fresh sample -> breaks the loop
        return response, ("livelock_break" if force_fresh else "miss"), upstream_ms
    return response, "miss_error", upstream_ms


def cache_key(payload: dict[str, Any], session_id: str | None = None) -> str:
    """session_id is None unless the caller passed the SESSION_HEADER (see
    session_id_of below) -- in that case the key is byte-identical to the
    original proxy's (same fields dict, same json.dumps, same hash), so a
    caller that never sets the header gets exactly the old behavior (and
    does not get IV-D session scoping)."""
    fields = {name: payload.get(name) for name in KEY_FIELDS}
    if session_id:
        fields["session"] = session_id
    text = json.dumps(fields, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def session_id_of(headers: Any) -> str | None:
    return headers.get(SESSION_HEADER)


def is_cacheable(method: str, path: str, payload: Any) -> bool:
    if method != "POST" or "completions" not in path:
        return False
    if not isinstance(payload, dict) or "messages" not in payload:
        return False
    return True


def wants_stream(payload: Any) -> bool:
    return isinstance(payload, dict) and bool(payload.get("stream"))


def forward_upstream(
    method: str, path: str, headers: list[tuple[str, str]], body: bytes, timeout: float = 600.0
) -> tuple[tuple[int, list[tuple[str, str]], bytes], bool, float]:
    url = UPSTREAM_BASE + path
    req = urllib.request.Request(url, data=body if body else None, method=method)
    for key, value in headers:
        if key.lower() in STRIP_HEADERS:
            continue
        req.add_header(key, value)
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_body = resp.read()
            result = (resp.status, resp.getheaders(), resp_body)
            ok = 200 <= resp.status < 300
    except urllib.error.HTTPError as exc:
        resp_body = exc.read()
        result = (exc.code, list(exc.headers.items()) if exc.headers else [], resp_body)
        ok = False
    except Exception as exc:  # connection failure etc. -- reported to the client as a 502
        resp_body = json.dumps({"error": f"t0_cache_proxy upstream error: {exc}"}).encode("utf-8")
        result = (502, [], resp_body)
        ok = False
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, ok, elapsed_ms


def forward_upstream_stream(
    method: str,
    path: str,
    headers: list[tuple[str, str]],
    body: bytes,
    on_start: Callable[[int, list[tuple[str, str]]], None],
    on_chunk: Callable[[bytes], None],
    timeout: float = 600.0,
) -> tuple[tuple[int, list[tuple[str, str]], bytes], bool, float]:
    """The streaming version of forward_upstream. While the upstream
    responds over SSE, forwards each piece to on_chunk as received (without
    delay) while simultaneously collecting it into a buffer, and once the
    stream ends, returns (status, headers, the whole buffer).

    on_start(status, headers) is called exactly once, right after the status
    code is confirmed 2xx and before the first byte is read -- the caller
    should stream the response headers to the client here (without
    Content-Length). If the upstream is not 2xx, or the connection itself
    fails, on_start/on_chunk are never called and this returns with
    ok=False -- since nothing has been sent to the client yet in that case,
    the caller can handle it exactly like forward_upstream's error response
    (as a plain non-stream error response). If the failure happens after
    on_start was already called (mid-stream), the headers/part of the body
    have already gone out to the client and cannot be undone, so this
    returns ok=False carrying only whatever bytes were received so far --
    the caller must not send anything further.

    Chunk boundaries respect exactly what the upstream actually sent:
    readline() is used instead of read(n) because SSE is a line-oriented
    protocol of `data: {...}\\n\\n` records, and requesting a large n with
    read(n) would make http.client wait (by repeatedly reading the socket
    internally) until the next chunk (the next token) arrives to fill that
    n, which can introduce streaming delay. readline() returns as soon as
    one line arrives, so there is no delay."""
    url = UPSTREAM_BASE + path
    req = urllib.request.Request(url, data=body if body else None, method=method)
    for key, value in headers:
        if key.lower() in STRIP_HEADERS:
            continue
        req.add_header(key, value)
    start = time.perf_counter()
    buf = bytearray()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            resp_headers = resp.getheaders()
            if not (200 <= status < 300):
                resp_body = resp.read()
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return (status, resp_headers, resp_body), False, elapsed_ms
            on_start(status, resp_headers)
            while True:
                line = resp.readline(STREAM_READLINE_CAP)
                if not line:
                    break
                buf.extend(line)
                on_chunk(line)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return (status, resp_headers, bytes(buf)), True, elapsed_ms
    except urllib.error.HTTPError as exc:
        resp_body = exc.read()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return (exc.code, list(exc.headers.items()) if exc.headers else [], resp_body), False, elapsed_ms
    except Exception as exc:  # connection failure, or the stream was cut off mid-way
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if buf:
            # The headers and part of the body have already been streamed to
            # the client and cannot be undone -- return failure carrying only
            # the bytes received so far (never stored in the cache).
            return (0, [], bytes(buf)), False, elapsed_ms
        resp_body = json.dumps({"error": f"t0_cache_proxy upstream error: {exc}"}).encode("utf-8")
        return (502, [], resp_body), False, elapsed_ms


class ProxyHandler(BaseHTTPRequestHandler):
    server_version = "T0CacheProxy/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        pass  # access logging goes to the jsonl log (log_call) instead, so the default stderr log is disabled

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0) or 0)
        return self.rfile.read(length) if length else b""

    def _send(self, status: int, headers: list[tuple[str, str]], body: bytes, cache_result: str) -> None:
        self.send_response(status)
        has_content_type = False
        for key, value in headers:
            if key.lower() in STRIP_HEADERS:
                continue
            if key.lower() == "content-type":
                has_content_type = True
            self.send_header(key, value)
        if not has_content_type:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-T0-Cache-Result", cache_result)
        self.end_headers()
        self.wfile.write(body)

    def _send_stream_headers(self, status: int, headers: list[tuple[str, str]], cache_result: str) -> None:
        """Sends only the streaming response's status line/headers (the body
        goes out separately via _write_chunk). Since the body length can't
        be known ahead of time (the SSE hasn't finished yet, and even a hit
        doesn't implement chunked encoding directly), Content-Length is
        omitted and the connection is closed after this response, marking
        the body's end with EOF -- the simplest, most accurate framing
        available within the standard library."""
        self.close_connection = True
        self.send_response(status)
        has_content_type = False
        for key, value in headers:
            if key.lower() in STRIP_HEADERS:
                continue
            if key.lower() == "content-type":
                has_content_type = True
            self.send_header(key, value)
        if not has_content_type:
            self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.send_header("X-T0-Cache-Result", cache_result)
        self.end_headers()

    def _write_chunk(self, chunk: bytes) -> None:
        self.wfile.write(chunk)
        self.wfile.flush()  # flush immediately per chunk so buffering doesn't introduce delay

    def _handle_stream_cacheable(
        self, method: str, payload: dict[str, Any], body: bytes, t_start: float
    ) -> None:
        """Called only when MODE_ON and cacheable and wants_stream(payload).
        On a hit, replays the stored SSE bytes as-is (no upstream call); on
        a miss/livelock_break, forwards the upstream SSE to the client as
        received (without delay) while simultaneously collecting it for the
        cache -- reuses resolve_cached as-is so no-single-flight/
        no-coalescing/the livelock breaker apply identically to the
        non-stream path."""
        session_id = session_id_of(self.headers)
        key = cache_key(payload, session_id)
        started = False

        def on_start(status: int, resp_headers: list[tuple[str, str]]) -> None:
            nonlocal started
            started = True
            # Both miss and livelock_break arrive here -- resolve_cached only
            # finalizes the label (miss vs livelock_break) after do_forward
            # finishes, but the headers have already gone out by then, so
            # the wire header is always "miss". The accurate final
            # classification is kept in the jsonl log's cache_result instead
            # (auditing goes by the log -- see the module docstring/CacheStore).
            self._send_stream_headers(status, resp_headers, "miss")

        def on_chunk(chunk: bytes) -> None:
            self._write_chunk(chunk)

        def do_forward() -> tuple[Any, bool, float]:
            return forward_upstream_stream(
                method, self.path, list(self.headers.items()), body, on_start, on_chunk
            )

        response, result_kind, upstream_ms = resolve_cached(STORE, key, True, do_forward)
        status, headers, resp_body = response

        if result_kind == "hit":
            self._send_stream_headers(status, headers, "hit")
            self._write_chunk(resp_body)
        elif not started:
            # Failed before the headers were sent (miss_error) -- nothing has
            # reached the client yet, so this can fall back to a plain
            # non-stream error response.
            self._send(status, headers, resp_body, result_kind)
        # else: either miss/livelock_break succeeded (headers + the full
        #   body were already streamed) or miss_error failed mid-stream
        #   (headers + part of the body already went out) -- neither case
        #   has anything left to send.

        total_ms = (time.perf_counter() - t_start) * 1000.0
        log_call(
            {
                "ts": time.time(),
                "t0_cache_mode": "on",
                "method": method,
                "path": self.path,
                "cacheable": True,
                "cache_result": result_kind,
                "key_sha256": key,
                "session": session_id,
                "status": status,
                "elapsed_ms": round(total_ms, 3),
                "upstream_elapsed_ms": round(upstream_ms, 3) if upstream_ms is not None else None,
                "response_bytes": len(resp_body),
            }
        )

    def _handle(self, method: str) -> None:
        t_start = time.perf_counter()
        body = self._read_body()

        if self.path == "/__t0_health":
            self._send(200, [("Content-Type", "text/plain")], b"ok", "health")
            return

        payload: Any = None
        if body:
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                payload = None

        cacheable = is_cacheable(method, self.path, payload)

        if MODE_ON and cacheable and wants_stream(payload):
            # stream:true can't be sent all at once after collecting the full
            # response (it must stream from the first token) -- branch into a
            # separate path (_handle_stream_cacheable).
            self._handle_stream_cacheable(method, payload, body, t_start)
            return

        def do_forward() -> tuple[Any, bool, float]:
            return forward_upstream(method, self.path, list(self.headers.items()), body)

        key = ""
        session_id = session_id_of(self.headers)
        if not MODE_ON:
            response, _ok, upstream_ms = do_forward()
            result_kind = "disabled"
        elif not cacheable:
            response, _ok, upstream_ms = do_forward()
            result_kind = "not_cacheable"
        else:
            key = cache_key(payload, session_id)
            response, result_kind, upstream_ms = resolve_cached(STORE, key, False, do_forward)

        status, headers, resp_body = response
        self._send(status, headers, resp_body, result_kind)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        _now = time.time()
        record_body(method, self.path, body, _now - total_ms / 1000.0, _now,
                    cacheable, key, upstream_ms, len(resp_body), status)
        log_call(
            {
                "ts": _now,
                "t0_cache_mode": "on" if MODE_ON else "off",
                "method": method,
                "path": self.path,
                "cacheable": cacheable,
                "cache_result": result_kind,
                "key_sha256": key,
                "session": session_id,
                "status": status,
                "elapsed_ms": round(total_ms, 3),
                "upstream_elapsed_ms": round(upstream_ms, 3) if upstream_ms is not None else None,
                "response_bytes": len(resp_body),
            }
        )

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")


def main() -> int:
    global _log_file
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _log_file = LOG_PATH.open("a", encoding="utf-8")
    print(
        f"[t0-cache-proxy] mode={'on' if MODE_ON else 'off'} "
        f"listen={LISTEN_HOST}:{LISTEN_PORT} upstream={UPSTREAM_BASE} log={LOG_PATH}",
        flush=True,
    )
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
