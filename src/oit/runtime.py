#!/usr/bin/env python3
"""Native software object-directory helper for exact, safe tool memoization."""

from __future__ import annotations

import atexit
import hashlib
import os
import random
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

import torch

from .trace_utils import stable_serialize
from .state_epoch import GLOBAL, StateEpochs
from .tool_registry import REGISTRY, safe_tools
from .native import load_extension

SAFE_TOOLS = safe_tools()
RUNTIME_ONLY_KWARGS = {
    "callbacks",
    "callback_manager",
    "config",
    "metadata",
    "run_id",
    "run_manager",
    "run_name",
    "tags",
    "tool_call_id",
    "verbose",
}


def semantic_tool_input(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Remove LangChain execution metadata from a deterministic tool key."""

    semantic_kwargs = {
        key: value for key, value in kwargs.items() if key not in RUNTIME_ONLY_KWARGS
    }
    if len(args) == 1 and not semantic_kwargs:
        return args[0]
    return {"args": list(args), "kwargs": semantic_kwargs}


def signed_u64(value: int) -> int:
    return value if value < (1 << 63) else value - (1 << 64)


def _fingerprint(value: Any) -> str:
    """Same digest scheme lookup() uses for keys, applied to an output value
    (audit's mismatch check compares two of these, never the raw values)."""
    return hashlib.blake2b(
        stable_serialize(value).encode("utf-8", errors="replace"), digest_size=16
    ).hexdigest()


@dataclass
class Lookup:
    eligible: bool
    hit: bool
    digest: str
    key: str
    lookup_ns: float
    output: Any = None
    pending_match: bool = False
    reused: bool = False
    wait_ns: float = 0.0
    task: str = ""
    tool: str = ""
    task_id: str | None = None
    scope_kind: str = ""
    lo: int = 0
    hi: int = 0
    version: str = ""
    input_obj: Any = None
    hidden: Any = None
    tool_obj: Any = None
    scope_token: Any = None
    _pending_event: threading.Event | None = None

    def metadata(self) -> dict[str, Any]:
        return {
            "p_object_eligible": self.eligible,
            "p_object_hit": self.hit,
            "p_object_pending_match": self.pending_match,
            "p_object_reused": self.reused,
            "p_object_digest": self.digest,
            "p_object_lookup_ns": self.lookup_ns,
            "p_object_wait_ns": self.wait_ns,
            "p_object_scope": self.scope_kind,
            "p_object_runtime": "blake2b128_plus_native_cxx_directory",
        }


# Default bound on shared (pure/state) identities: 64K entries ~= 3 MB of 48-byte OIT
# entries (16 B key + 16 B fingerprint + 16 B metadata), far above the shared working
# set of every evaluated workload. None keeps the original unbounded behavior.
DEFAULT_SHARED_CAPACITY = 65536

# Default sampling probability for continuous audits. None (the ctor default)
# keeps reading P_OBJECT_AUDIT_P at construction time, falling back to this
# string; 0 disables audits entirely.
DEFAULT_AUDIT_P = 0.05


class OITRuntime:
    def __init__(
        self,
        mode: str,
        capacity: int = 65536,
        shared_capacity: int | None = DEFAULT_SHARED_CAPACITY,
        audit_p: float | None = None,
    ) -> None:
        if mode not in {"observe", "memoize"}:
            raise ValueError(f"unsupported P-Object mode: {mode}")
        self.mode = mode
        self.extension = load_extension(verbose=False)
        self.directory = self.extension.ExactRuntimeState(capacity)
        self.outputs: dict[str, Any] = {}
        self.pending: dict[str, threading.Event] = {}
        self.sequence = 0
        self._lock = threading.Lock()

        # Per-resource state epochs -- shared by every scope="state" tool;
        # "pure"/"task" tools never touch this.
        self.epochs = StateEpochs()

        # OIT capacity: task-scoped keys are erased at end_task(); shared
        # (pure/state) keys are LRU-bounded at shared_capacity
        # (DEFAULT_SHARED_CAPACITY); None = unbounded (the original default).
        self.shared_capacity = shared_capacity
        self._shared_lru: "OrderedDict[str, tuple[int, int]]" = OrderedDict()
        self._task_keys: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
        # task_ids end_task() has already erased -- so a late-committing owner
        # whose lookup() predates end_task (e.g. a slow tool call that
        # outlives its own sample) can be refused instead of leaking an
        # orphan into self.outputs that end_task can never reach again (that
        # task_id won't be end_task()'d a second time).
        self._ended_tasks: set[str] = set()

        # Continuous audits: one real mismatch excludes the exact (benchmark,
        # tool, version) from reuse outright, via self._excluded, until a
        # human bumps the tool's version.
        self.audit_p = (
            audit_p
            if audit_p is not None
            else float(os.environ.get("P_OBJECT_AUDIT_P", str(DEFAULT_AUDIT_P)))
        )
        self._audit_counts: dict[tuple[str, str], dict[str, int]] = {}
        self._excluded: set[tuple[str, str, str]] = set()
        self._audit_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="p_object_audit")
            if self.audit_p > 0.0
            else None
        )
        if self._audit_executor is not None:
            # Best-effort: stop accepting new audit work at interpreter exit
            # instead of relying on ThreadPoolExecutor's own default atexit
            # join, which waits for every worker thread it ever spawned.
            # wait=False only stops queuing new tasks -- a recompute() that
            # never returns (the same class of hazard wait()'s docstring
            # documents for an unconfigured WolframAlpha call) can still
            # delay process exit until that one task finishes.
            atexit.register(self._audit_executor.shutdown, wait=False)

    def lookup(
        self,
        task: str,
        tool_name: str,
        input_obj: Any,
        state_epoch: Any = "immutable",
        *,
        task_id: str | None = None,
        tool_obj: Any = None,
    ) -> Lookup:
        normalized_task = task.lower()
        normalized_tool = tool_name.lower()
        spec = REGISTRY.get((normalized_task, normalized_tool))
        if spec is None:
            return Lookup(False, False, "", "", 0.0)

        # Eventually consistent read of a prior audit mismatch (see audit()
        # below): a stale read here just means one more call reuses this
        # exact (benchmark, tool, version) before the exclusion is visible,
        # which the next lookup for it self-corrects. Excluded until a human
        # bumps the tool's version -- REGISTRY itself is never mutated.
        if (normalized_task, normalized_tool, spec.version) in self._excluded:
            return Lookup(False, False, "", "", 0.0)

        # Implementation identity: an identity names the implementation, not
        # just the tool name -- a (benchmark, tool) key can be reused by more
        # than one distinct object (e.g. LATS math's env-step runner Tool is
        # literally named "simplecalc"/"wolframalpha" too). When declared,
        # only tool_obj's own class is eligible for this entry; no tool_obj
        # at all is ineligible, same as an unreadable hidden_inputs.
        if spec.impl is not None:
            if tool_obj is None:
                return Lookup(False, False, "", "", 0.0)
            impl_name = f"{type(tool_obj).__module__}.{type(tool_obj).__qualname__}"
            if impl_name not in spec.impl:
                return Lookup(False, False, "", "", 0.0)

        scope_kind = spec.scope
        if scope_kind == "task":
            if not task_id:
                # Safe default: a task-scoped tool called without a task_id
                # would be indistinguishable from a shared/global key, so
                # refuse to memoize it rather than risk leaking across tasks.
                return Lookup(False, False, "", "", 0.0)
            scope_token: Any = {"task_id": task_id}
        elif scope_kind == "state":
            read_scopes = list(spec.reads(input_obj)) if spec.reads else [GLOBAL]
            with self._lock:
                scope_token = self.epochs.epoch(read_scopes)
        else:
            scope_token = "pure"

        # Hidden inputs: a tool declaring these reads part of its real input
        # off its own tool object, not the call's args (e.g. HumanEval's
        # execute* tools and the tests they run code against) -- that part
        # must join the key, or two calls with the same args but different
        # hidden state would wrongly collide. None means unreadable (no
        # tool_obj, or the expected attribute/closure cell isn't there):
        # refuse to memoize rather than key on a known-partial input_obj.
        hidden_value: Any = None
        key_input = input_obj
        if spec.hidden_inputs is not None:
            hidden_value = spec.hidden_inputs(tool_obj)
            if hidden_value is None:
                return Lookup(False, False, "", "", 0.0)
            key_input = {"input": input_obj, "hidden": hidden_value}

        key_text = stable_serialize(
            {
                "task": normalized_task,
                "tool": normalized_tool,
                "input": key_input,
                "state_epoch": state_epoch,
                "version": spec.version,
                "scope": scope_token,
            }
        )
        digest_bytes = hashlib.blake2b(
            key_text.encode("utf-8", errors="replace"), digest_size=16
        ).digest()
        lo = signed_u64(int.from_bytes(digest_bytes[:8], "little"))
        hi = signed_u64(int.from_bytes(digest_bytes[8:], "little"))
        start_ns = time.perf_counter_ns()
        with self._lock:
            self.sequence += 1
            if hasattr(self.directory, "process_one"):
                native_hit, _slot, _entries = self.directory.process_one(
                    lo, hi, self.sequence, False, False
                )
            else:
                result = self.directory.process(
                    torch.tensor([lo], dtype=torch.int64),
                    torch.tensor([hi], dtype=torch.int64),
                    torch.tensor([self.sequence], dtype=torch.int64),
                    False,
                    False,
                )
                native_hit = int(result["hits"]) == 1
            digest = digest_bytes.hex()
            hit = native_hit and key_text in self.outputs
            pending_event = self.pending.get(key_text)
            pending_match = native_hit and not hit and pending_event is not None
            if not hit and pending_event is None:
                pending_event = threading.Event()
                self.pending[key_text] = pending_event
            output = self.outputs.get(key_text) if hit and self.mode == "memoize" else None
            if scope_kind == "task":
                self._task_keys[task_id][key_text] = (lo, hi)
            elif (
                self.shared_capacity is not None
                and hit
                and scope_kind in ("pure", "state")
                and key_text in self._shared_lru
            ):
                self._shared_lru.move_to_end(key_text)
        lookup_ns = float(time.perf_counter_ns() - start_ns)
        return Lookup(
            eligible=True,
            hit=hit,
            digest=digest,
            key=key_text,
            lookup_ns=lookup_ns,
            output=output,
            pending_match=pending_match,
            reused=hit and self.mode == "memoize",
            task=normalized_task,
            tool=normalized_tool,
            task_id=task_id,
            scope_kind=scope_kind,
            lo=lo,
            hi=hi,
            version=spec.version,
            input_obj=input_obj,
            hidden=hidden_value,
            tool_obj=tool_obj,
            scope_token=scope_token,
            _pending_event=pending_event,
        )

    def commit(self, lookup: Lookup, output: Any) -> None:
        if not lookup.eligible or lookup.hit:
            return
        with self._lock:
            if lookup.scope_kind == "task" and lookup.task_id in self._ended_tasks:
                # end_task() already ran for this key's task while this call
                # was still in flight (e.g. a slow owner that outlived its
                # own sample). Its directory slot is already gone and
                # end_task() won't run again for this task_id, so storing the
                # output now would leak it forever; just release any
                # follower, the same way abort() would, without reuse.
                pending_event = self.pending.pop(lookup.key, None)
                if pending_event is not None:
                    pending_event.set()
                return
            self.outputs[lookup.key] = output
            pending_event = self.pending.pop(lookup.key, None)
            if pending_event is not None:
                pending_event.set()
            if self.shared_capacity is not None and lookup.scope_kind in ("pure", "state"):
                self._shared_lru[lookup.key] = (lookup.lo, lookup.hi)
                self._shared_lru.move_to_end(lookup.key)
                while len(self._shared_lru) > self.shared_capacity:
                    evict_key, (evict_lo, evict_hi) = self._shared_lru.popitem(last=False)
                    self.directory.erase(evict_lo, evict_hi)
                    self.outputs.pop(evict_key, None)

    def wait(self, lookup: Lookup, timeout: float = 300.0) -> bool:
        """Wait for an identical in-flight call and attach its completed output.

        Bounded with a timeout (not an unconditional event.wait()): a LATS
        math run (lats_math, memoize mode) was once observed hanging for the
        full external timeout (3600s) with gpu_net_j~0 -- consistent with a
        tool call (e.g. WolframAlpha, which has no timeout anywhere in its
        own client library, and an unconfigured API key in this environment)
        never returning. Because the owner of that lookup never reaches
        commit()/abort(), any follower calling wait() on the same key was
        blocking forever too, turning one slow/stuck call into a
        whole-process hang. On timeout this returns False, which callers
        already treat exactly like "no reusable output" — they fall through
        and execute the tool themselves (see agentbench_probe.py's
        run/arun/task_call wrappers), so this doesn't change behavior on the
        fast path, only bounds the worst case.

        A plain timeout is not enough on lats_math, though: LATS runs its
        per-sample tool calls in a fixed thread pool via asyncio.to_thread,
        and the math action nests two memoized tools (the LATS runner tool
        wraps the wolframalpha/simplecalc tool). A py-spy/faulthandler dump
        of the hang showed ALL pool workers parked here in event.wait() as
        followers, so no worker was left free to run the owner whose commit
        would release them. The 300s timeout then fires per follower per
        tree expand, which stacks past the 3600s cap. This is the same
        coalescing hazard the T0 response proxy avoids by never merging
        concurrent calls. When P_OBJECT_NO_SINGLEFLIGHT is set we skip the
        concurrent wait entirely: followers recompute (cheap for these
        deterministic/fast-failing tools) and the sequential committed-hit
        cache (lookup.hit) still supplies the reuse. The default keeps the
        prior behavior so frozen cells are unchanged.
        """

        if os.environ.get("P_OBJECT_NO_SINGLEFLIGHT"):
            return False
        if not lookup.pending_match or lookup._pending_event is None:
            return False
        start_ns = time.perf_counter_ns()
        completed = lookup._pending_event.wait(timeout=timeout)
        lookup.wait_ns += float(time.perf_counter_ns() - start_ns)
        if not completed:
            return False
        with self._lock:
            if lookup.key not in self.outputs:
                return False
            lookup.output = self.outputs[lookup.key]
            lookup.reused = True
            return True

    def abort(self, lookup: Lookup) -> None:
        """Release in-flight followers when the owner tool call fails."""

        if not lookup.eligible or lookup.hit:
            return
        with self._lock:
            pending_event = self.pending.pop(lookup.key, None)
            if pending_event is not None:
                pending_event.set()

    def record_write(self, task: str, tool_name: str, input_obj: Any) -> None:
        """Bump the state epochs for whatever scopes ``tool_name`` declares as
        written by this call. No-op for tools that aren't scope="state"
        (pure/task tools have no declared writes)."""
        spec = REGISTRY.get((task.lower(), tool_name.lower()))
        if spec is None or spec.scope != "state" or spec.writes is None:
            return
        with self._lock:
            self.epochs.bump_many(spec.writes(input_obj))

    def signal_change(self, scopes: Any) -> None:
        """Record an external change signal (CDC/webhook/ETag/page revision/
        ...) at ``scopes``, independent of any tool call -- bumps the same
        epochs a declared write would."""
        with self._lock:
            self.epochs.bump_many(scopes)

    def end_task(self, task_id: str) -> None:
        """Erase every task-scoped key created under ``task_id`` (called when
        the harness advances past that task/sample). Releases any pending
        single-flight waiters for those keys so a straggler follower doesn't
        wait forever on a key that can never be committed anymore."""
        if not task_id:
            return
        with self._lock:
            self._ended_tasks.add(task_id)
            keys = self._task_keys.pop(task_id, None)
            if not keys:
                return
            for key_text, (key_lo, key_hi) in keys.items():
                self.directory.erase(key_lo, key_hi)
                self.outputs.pop(key_text, None)
                pending_event = self.pending.pop(key_text, None)
                if pending_event is not None:
                    pending_event.set()

    def audit(self, lookup: Lookup, recompute: Callable[[], Any]) -> Future | None:
        """Off-critical-path re-check of a served (memoized) hit, for shared
        (pure/state) tools only -- a task-scoped key is never reused across
        two calls that could disagree in the first place, so there's nothing
        to audit. Also skipped outright for a tool whose spec declares
        ``audit_safe=False`` -- e.g. HumanEval's code executors, which run
        candidate code into one shared module-globals namespace (see
        tool_registry.py's docstring): re-running one of those on a
        background thread could clobber a concurrent foreground call's
        function definitions, not just read stale data, so there is no safe
        way to audit them at all; they are checked by per-version profiling
        instead. Nothing is counted for a skip.

        No-op unless ``lookup`` was actually served from the cache and the
        audit_p coin flip passes. ``recompute`` re-runs the original tool in a
        background thread (so this never blocks the caller) and its result is
        compared against the served output by fingerprint. One real mismatch
        excludes this exact (benchmark, tool, version) from reuse from then on
        (``lookup()`` returns ineligible for it) until a human bumps the
        tool's version -- no minimum sample count, no confidence bound.

        Discarded, not counted as a mismatch, if the served call's own inputs
        have since moved on underneath it (a race, not a disagreement -- see
        ``_audit_inputs_still_valid``): the serve was valid for its own
        inputs either way. Checked both before AND after ``recompute()``
        runs -- a hidden input (or state epoch) can just as well change
        *during* recompute (e.g. ``recompute`` reads ``tool_obj.tests_i``
        live, and the next sample reassigns it while recompute is running) as
        before it; either window is a race, not a disagreement. Never raises:
        a failed recompute (exception in ``recompute`` or in the comparison)
        is simply dropped, counted as neither a mismatch nor a discard.
        """
        if not lookup.reused or self.audit_p <= 0.0:
            return None
        if lookup.scope_kind not in ("pure", "state"):
            return None
        spec = REGISTRY.get((lookup.task, lookup.tool))
        if spec is None or not spec.audit_safe:
            return None
        if random.random() >= self.audit_p:
            return None
        executor = self._audit_executor
        if executor is None:
            return None
        served_output = lookup.output
        task, tool, version = lookup.task, lookup.tool, lookup.version

        def run_audit() -> None:
            if not self._audit_inputs_still_valid(lookup):
                self._record_discarded(task, tool)
                return
            try:
                served_fp = _fingerprint(served_output)
                recomputed_fp = _fingerprint(recompute())
            except Exception:
                return
            if not self._audit_inputs_still_valid(lookup):
                # The race window is recompute() itself, not just the moment
                # before it (e.g. a sync hook's recompute reads tool_obj's
                # hidden state live, and the next sample reassigns it while
                # recompute is running): recompute would then reflect the new
                # input while served reflects the old, which is exactly the
                # same race the pre-check guards against, just landing later.
                # Discard, don't count it as a disagreement.
                self._record_discarded(task, tool)
                return
            self._record_audit(task, tool, version, mismatch=served_fp != recomputed_fp)

        return executor.submit(run_audit)

    def _audit_inputs_still_valid(self, lookup: Lookup) -> bool:
        """False if this served call's own inputs changed underneath it
        between lookup() and this (background, possibly delayed) audit --
        e.g. ExecutorTool.tests_i is reassigned when the next sample starts
        while a background audit on the previous sample is still pending.
        That's a race, not a mismatch: the serve was valid for the inputs it
        actually had. Re-reads hidden_inputs/reads straight from the current
        tool_registry.REGISTRY spec (not from ``lookup``, which only carries
        what lookup() captured at the time)."""
        spec = REGISTRY.get((lookup.task, lookup.tool))
        if spec is None:
            return False
        if spec.hidden_inputs is not None and spec.hidden_inputs(lookup.tool_obj) != lookup.hidden:
            return False
        if lookup.scope_kind == "state":
            read_scopes = list(spec.reads(lookup.input_obj)) if spec.reads else [GLOBAL]
            with self._lock:
                current_token = self.epochs.epoch(read_scopes)
            if current_token != lookup.scope_token:
                return False
        return True

    def _record_audit(self, task: str, tool: str, version: str, *, mismatch: bool) -> None:
        with self._lock:
            counts = self._audit_counts.setdefault(
                (task, tool), {"audits": 0, "mismatches": 0, "discarded": 0}
            )
            counts["audits"] += 1
            if mismatch:
                counts["mismatches"] += 1
                self._excluded.add((task, tool, version))

    def _record_discarded(self, task: str, tool: str) -> None:
        with self._lock:
            counts = self._audit_counts.setdefault(
                (task, tool), {"audits": 0, "mismatches": 0, "discarded": 0}
            )
            counts["discarded"] += 1

    def audit_stats(self) -> dict[tuple[str, str], dict[str, Any]]:
        with self._lock:
            stats: dict[tuple[str, str], dict[str, Any]] = {}
            for key, counts in self._audit_counts.items():
                task, tool = key
                spec = REGISTRY.get(key)
                excluded = spec is not None and (task, tool, spec.version) in self._excluded
                stats[key] = {
                    "audits": counts["audits"],
                    "mismatches": counts["mismatches"],
                    "discarded": counts["discarded"],
                    "excluded": excluded,
                }
            return stats
