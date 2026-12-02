#!/usr/bin/env python3
"""Shared helpers for the single-trajectory-scope experiment (Sec. VI-E "scope of benefit"
for single-trajectory agents -- ReAct/LLMCompiler/mini-SWE/tau -- and the OIT
eviction-policy / long-running-scalability analysis that Fig. 9 also draws on).

Everything here builds on common.tool_reuse_replay (READ ONLY, imported below, never
edited) -- ToolEvent/key_digest/replay() are that module's own machinery, reused as-is so
these numbers stay defined exactly the same way as the main E1c-2 replay (same key scheme,
same read/write/epoch rules, same verified-hit definition).

Two additions live here that tool_reuse_replay.py does not need for its own purpose:

  1. replay_capped() -- same key scheme and hit/verify/mismatch rules as replay(), but the
     domain(=cross-task-shared) side of the cache is bounded by an LRU of size `domain_cap`
     entries instead of an unbounded dict. The task-scoped side is left unbounded on purpose:
     a task_scope is unique to one session by construction (nothing outside that session ever
     looks it up again), so whether or not it is physically retired at session end cannot
     change any hit/miss outcome -- only the *resident size* accounting cares about retirement
     (see g3g5_identity_growth.py). domain_cap=None must reproduce replay() exactly; main()
     below asserts that equivalence before any script trusts this function.
  2. session_identity_counts() -- walks the same event stream and records, per session
     (=task_scope, in first-appearance order), how many *new* OIT entries that session causes
     to be created (task-scoped and domain-shared separately), plus the set of output
     fingerprints it touches (an upper bound on distinct resident objects, i.e. the OPT side).
     replay() itself only reports aggregate hit/byte/time counters, not this per-session
     breakdown, so there is nothing to reuse there for this specific question.

Also imported cross-group by
experiments/06_oit_scaling (fig09's oit_working_set.py, for OIT_ENTRY_BYTES and
session_identity_counts() only).
"""
from __future__ import annotations

import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402
from common.tool_reuse_replay import (  # noqa: E402
    ReplayStats,
    ToolEvent,
    key_digest,
    load_agentbench,
    load_swe_bench_lite,
    load_tau,
    replay,
)

OUT = PROCESSED / "sec6_scope"

# Explicit per-OIT-entry size assumption used everywhere below (stated once, single source).
# 16 B key digest (blake2b-128, matches key_digest()'s digest_size=16) + 16 B fingerprint
# (blake2b-128 output_fp, same digest width) + ~16 B bookkeeping (slot/refcount/tier/version
# fields, sized against the native runtime's directory entry layout and the RTL placement
# table's per-entry state/tier/ref/ver fields, rounded to a clean 48 B/entry rather than the
# exact RTL bit count since the OIT itself is a plain host hash map, not the RTL).
OIT_ENTRY_BYTES = 48

# src/opt/rtl/opt_placement_table.sv: ENTRIES=2048, WAYS=8 (SETS=256, tree-PLRU per set).
OPT_ENTRIES = 2048
OPT_WAYS = 8


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile, no numpy dependency (matches this module's no-numpy sibling
    files). p in [0, 100]. Empty input -> 0.0 (caller sites here always guard n>0 anyway)."""
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round(p / 100.0 * (len(xs) - 1)))))
    return xs[idx]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def replay_capped(events: Iterable[ToolEvent], policy: str, domain_cap: int | None) -> ReplayStats:
    """replay() with the domain(cross-task-shared) cache bounded to an LRU of `domain_cap`
    entries. domain_cap=None -> unbounded (must equal replay() bit-for-bit; asserted in
    each caller's self-check). Only meaningful for policy=='global' (same_task never touches
    the domain cache at all, so capping it is a no-op there by construction)."""
    stats = ReplayStats()
    epoch: dict[str, int] = defaultdict(int)
    task_cache: dict[str, tuple[str, str, str]] = {}
    domain_cache: "OrderedDict[str, tuple[str, str, str]]" = OrderedDict()
    for ev in events:
        stats.calls += 1
        stats.total_bytes += ev.output_bytes
        if ev.elapsed_ms is not None:
            stats.total_ms += ev.elapsed_ms
            stats.timed_calls += 1
        if ev.is_write:
            epoch[ev.task_scope] += 1
            continue
        if not ev.is_read:
            continue
        stats.read_calls += 1
        e = epoch[ev.task_scope]
        task_key = key_digest(("task", ev.task_scope, ev.tool, ev.input_key, e))
        domain_key = (
            key_digest(("domain", ev.share_domain, ev.tool, ev.input_key, 0))
            if policy == "global" and e == 0
            else None
        )

        provider = task_cache.get(task_key)
        if provider is None and domain_key is not None and domain_key in domain_cache:
            provider = domain_cache[domain_key]
            domain_cache.move_to_end(domain_key)  # LRU touch on hit

        if provider is not None:
            provider_scope, provider_group, provider_fp = provider
            stats.hits += 1
            if provider_fp != ev.output_fp:
                stats.mismatch_hits += 1
                continue
            stats.verified_hits += 1
            if provider_scope != ev.task_scope:
                stats.cross_task_hits += 1
                if provider_group == ev.group_id:
                    stats.cross_retrial_hits += 1
                else:
                    stats.cross_group_hits += 1
                    stats.cross_group_bytes += ev.output_bytes
            stats.avoided_bytes += ev.output_bytes
            if ev.elapsed_ms is not None:
                stats.avoided_ms += ev.elapsed_ms
            continue

        if ev.success:
            value = (ev.task_scope, ev.group_id, ev.output_fp)
            task_cache[task_key] = value
            if domain_key is not None:
                if domain_cap is not None and domain_key not in domain_cache and len(domain_cache) >= domain_cap:
                    domain_cache.popitem(last=False)  # evict least-recently-used
                domain_cache[domain_key] = value
    return stats


def session_identity_counts(events: list[ToolEvent], policy: str) -> tuple[
    list[str], dict[str, int], dict[str, int], dict[str, set[str]]
]:
    """Per-session (=task_scope) OIT identity creation, replaying the same key scheme as
    replay()/replay_capped() but recording *creation*, not hit/miss stats.

    Returns (session_order, new_task_keys_by_session, new_domain_keys_by_session,
    resident_fingerprints_by_session):
      - session_order: task_scope in first-appearance order (defines the "concatenated
        long-running stream" order used for the cumulative-growth numbers).
      - new_task_keys_by_session[s]: count of fresh task-scoped OIT entries created while
        processing session s's events (always session-local: a task_scope namespace can
        never collide across sessions, so these never get reused by a later session).
      - new_domain_keys_by_session[s]: count of fresh domain(cross-task-shared) OIT entries
        first created during session s (only ever nonzero under policy=='global'; a domain
        key created in an earlier session is a hit, not a new entry, in whichever later
        session repeats it -- this dict attributes the entry to its *creator* session only).
      - resident_fingerprints_by_session[s]: set of ev.output_fp for every successful read in
        session s -- the OPT-side "how many distinct objects would need to stay resident if
        nothing ever evicted" upper bound (content-addressed, so two different keys that
        happen to produce byte-identical output count once, matching the paper's own
        key-match-vs-fingerprint-match distinction).
    """
    order: list[str] = list(dict.fromkeys(ev.task_scope for ev in events))
    epoch: dict[str, int] = defaultdict(int)
    seen_task_keys: set[str] = set()
    seen_domain_keys: set[str] = set()
    new_task = defaultdict(int)
    new_domain = defaultdict(int)
    resident_fp: dict[str, set[str]] = defaultdict(set)

    for ev in events:
        if ev.is_write:
            epoch[ev.task_scope] += 1
            continue
        if not ev.is_read:
            continue
        e = epoch[ev.task_scope]
        task_key = key_digest(("task", ev.task_scope, ev.tool, ev.input_key, e))
        domain_key = (
            key_digest(("domain", ev.share_domain, ev.tool, ev.input_key, 0))
            if policy == "global" and e == 0
            else None
        )
        hit = task_key in seen_task_keys or (domain_key is not None and domain_key in seen_domain_keys)
        if not hit and ev.success:
            seen_task_keys.add(task_key)
            new_task[ev.task_scope] += 1
            if domain_key is not None:
                seen_domain_keys.add(domain_key)
                new_domain[ev.task_scope] += 1
        if ev.success:
            resident_fp[ev.task_scope].add(ev.output_fp)
    return order, dict(new_task), dict(new_domain), dict(resident_fp)


TOOL_EVENT_FAMILIES = {
    "tau_historical": load_tau,
    "agentbench_lats_14b": load_agentbench,
    "swe_bench_lite_minisweagent": load_swe_bench_lite,
}


# --- response-cache proxy log locations (response-identity family, overhead/cross-task) ---
# The 6 single-trajectory AgentBench cells that both the streaming-fixed T0 matrix and the
# llm_trace_replay fixed-trace replay cover -- search-based cells (lats_*/abmcts_*/aflow_*)
# are out of scope for this single-trajectory question.
SINGLE_TRAJ_CELLS = [
    "react_hotpotqa", "react_math", "react_humaneval",
    "llmcompiler_hotpotqa", "llmcompiler_math", "llmcompiler_humaneval",
]


def read_proxy_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def e9_streaming_proxy_paths() -> list[tuple[str, str, Path]]:
    """(cell, rep, path) for RAW/e9_t0_matrix_streaming/<cell>/cache_r{1,2}/proxy_log.jsonl
    -- the streaming-capable T0 proxy re-run (post-fix), 2 ok reps x 6 single-trajectory
    cells. Chosen as canonical over the older RAW/e9_t0_matrix/<cell>/cache_r1/ (pre-fix,
    every row there is cache_result=='not_cacheable' -- the proxy never even computed a key)
    and over RAW/llm_trace_replay/<cell>/replay_on*/ (same 6 cells, real keys, but only 1
    rep for react/llmcompiler there vs. 2 reps here -- see individual scripts for where
    replay_on*/replay_off* is used instead, e.g. the paired hit/miss overhead comparison)."""
    base = RAW / "e9_t0_matrix_streaming"
    out = []
    for cell in SINGLE_TRAJ_CELLS:
        for rep in ("cache_r1", "cache_r2"):
            p = base / cell / rep / "proxy_log.jsonl"
            if p.exists() and read_proxy_log(p):
                out.append((cell, rep, p))
    return out


def llm_trace_replay_paths(cell: str, arm: str) -> list[Path]:
    """arm: 'replay_on' or 'replay_off' under RAW/llm_trace_replay/<cell>/ -- fixed
    captured-trace replay used to isolate T0 proxy overhead from tool/GPU execution time (the
    same source the total_time_saving.csv/total_energy_saving.csv figures already draw on).
    react_hotpotqa additionally has _r2/_r3 reps; globbed here so all available reps are
    included."""
    base = RAW / "llm_trace_replay" / cell
    return sorted(base.glob(f"{arm}*/proxy_log.jsonl"))


def self_check_replay_capped() -> None:
    """domain_cap=None must reproduce replay() exactly, for every family and both policies --
    run once at import/main time by each script that relies on replay_capped()."""
    for name, loader in TOOL_EVENT_FAMILIES.items():
        events = loader()
        for policy in ("same_task", "global"):
            a = replay(events, policy)
            b = replay_capped(events, policy, None)
            assert a == b, f"replay_capped(domain_cap=None) diverged from replay() for {name}/{policy}"


if __name__ == "__main__":
    self_check_replay_capped()
    print("self-check ok: replay_capped(domain_cap=None) == replay() for all ToolEvent families/policies")
