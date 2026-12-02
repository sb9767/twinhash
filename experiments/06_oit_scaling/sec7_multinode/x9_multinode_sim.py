#!/usr/bin/env python3
"""Sec. VII: multi-node OIT organization sim.

Every experiment in the paper ran on a single H200. How does OIT (Object
Identity Table: key -> content fingerprint) reuse hold up once sessions are spread across a
multi-node serving cluster? We cannot run real multi-node hardware, so this is a small
trace-driven estimate built entirely on top of the traces/replay machinery the rest of the
paper already uses -- read-only imports, no new data collection.

Everything here builds on experiments/02_reuse_e2e/scope/g3g5_common.py (READ ONLY, imported
below, never edited), which itself builds on common.tool_reuse_replay (also read-only):
ToolEvent / key_digest / replay() / ReplayStats / TOOL_EVENT_FAMILIES / read_proxy_log are that
pair's own machinery, reused as-is so "reuse" keeps exactly the same definition (same key
scheme, same read/write/epoch rules, same verified-vs-mismatch distinction) it has everywhere
else in this paper. Only the policy='global' side of replay() is swept here: under
policy='same_task' the only key ever checked is the task-scoped one, which embeds task_scope
itself, so no two sessions could ever share a hit regardless of which node they land on --
node topology is a no-op for 'same_task' by construction, so there is nothing to sweep there.

Model
-----
"Session" = one unit of routing = ToolEvent.task_scope (one trial/trajectory/instance for the
tau/AgentBench/SWE families; one run -- i.e. one proxy_log.jsonl rep dir -- for the response-key
families, matching the task framing "task_scope / trajectory, or run for response streams"
directly onto the field that already carries this meaning). "Same task" for affinity routing
= ToolEvent.group_id (same convention every other analysis script uses for cross-retrial
grouping).

Routing (which node a session's compute lands on):
  - random: independent uniform draw per session, 5 seeds (route_random).
  - affinity: hash(group_id) mod N, so retrials/reps of the same task always land together
    (route_affinity). Deterministic, one trial (no seed axis -- there is no randomness left).

OIT organization (which node an *object* lives on, and who may see the object a given session
does not itself hold):
  (i)   node_local: a node only ever reuses what it itself has produced. Implemented by
        partitioning the event stream by each session's assigned node (preserving each node's
        own relative order) and calling the real replay() independently per partition, then
        summing ReplayStats -- this *is* "a node only sees its own history" with zero new hit/
        miss logic to get wrong, and it makes the N=1 case trivially exact (one partition = the
        whole stream = replay(events, 'global') itself).
  (ii)  global_sharded: one logical OIT, no node-local visibility limit -- any node can hit any
        object -- but each individual OIT *key* physically lives on exactly one node, chosen by
        hashing the key (owner_of_key), independent of routing or placement history. A lookup
        or a hit is "remote" when the requesting node != that key's owner.
  (iii) global_replicated: same as (ii), except a verified REMOTE hit additionally leaves a
        replica of that key behind on the reading node (triggered by first remote *use*, per
        the task wording -- a write/miss never seeds a replica by itself, only a later remote
        read does), so a second read of the same key from the same node becomes local.

(ii) and (iii) reuse replay()'s exact key/epoch/hit/verified/mismatch bookkeeping (same
variable names, same control flow as g3g5_common.py's replay_capped() -- that file's own
precedent for "small delta on top of replay()'s loop, self-checked against the original").
Because node placement never changes *whether* a key is in the shared logical cache, only
*where* serving it has to reach, verified_hits under (ii)/(iii) is asserted equal to
replay(events, 'global').verified_hits at every N, not just N=1 (see run_stream). Only (i)
loses hits as N grows.

Response-key streams
---------------------
results/raw/e9_t0_matrix/*/*/proxy_log.jsonl, restricted to the search-based lats_* cells
(lats_hotpotqa/humaneval/math/webshop are the only search-based families actually present under
this path on disk -- abmcts_*/aflow_* results live under other result trees entirely, outside
the path this task named, so they are not included here; noted rather than silently chased).
Canonical arms = the plain "cache_r<N>" and "joint_r<N>" rep directories only (arm_prefix
regex "^<prefix>_r\\d+$") -- this excludes archived/failed reruns (leading-underscore dirs:
_failed_timeout_*, _retry_archive_*, _smoke_archive_*, _fixcamp_*, _frozen_*_archive_*) and
ad-hoc debug variants (e.g. joint_r1_fix_nosingleflight) that don't match the plain naming.
baseline_r*/t3only_r* are dropped outright: every row in them has cache_result=='disabled'
(T0 cache off), so they carry no response-key reuse signal at all. One further exclusion is
data-driven, not name-based: lats_hotpotqa/cache_r1 has 107,654 lines with a single key_sha256
covering >85% of them -- the same runaway signature experiments/05_validity_drift/sec6e_guard_ablation/x2_scan_proxy_runaways.py
flags (>=10k lines, one key >=50% share) elsewhere in this repo; excluded here by that same
rule, not treated as reuse signal. See x9_multinode_response_stream_manifest.csv for the full
included/excluded list.

Each cacheable proxy request becomes one ToolEvent: input_key=key_sha256 (the proxy's own
content-addressing key -- a hit only ever serves the bytes recorded under an exact key match,
so there is no separate "same input, different output" axis the way there is for tool calls);
output_fp is set equal to that same key, which makes mismatch_hits structurally 0 and
verified_hits == hits for this family by construction (replay()'s mismatch check still runs,
it simply never fires -- documented here rather than special-cased away). is_read=True/
is_write=False always (a response cache has no separate write-then-invalidate step -- it is a
pure get-or-compute-and-store, closer to ToolEvent's domain-shared case than its task/epoch
case). share_domain=f"resp::{cell}" and group_id=cell, so cross-cell key collisions (which do
not occur in practice -- different benchmarks, different prompts) still cannot share, and
cross-rep-within-cell reuse (the actual signal: the same problem set run twice) is exactly the
domain-shared / cross_retrial path replay() already has a name for. Events across all reps of a
stream are globally sorted by their recorded wall-clock ts (real chronological order), not by
rep-name string order.

Outputs (results/processed/sec7_multinode/, this script's only write target, honours
TWINHASH_PROCESSED):
  x9_multinode_raw.csv                        one row per (stream, N, routing, seed, organization)
  x9_multinode_summary.csv                    raw rows aggregated over the random-routing seeds
  x9_multinode_response_stream_manifest.csv   which proxy_log.jsonl reps went into the two
                                               response streams, and why any candidate was excluded

"""
from __future__ import annotations

import csv
import hashlib
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW, ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_reuse_e2e"))
from scope.g3g5_common import (  # noqa: E402
    ReplayStats,
    ToolEvent,
    TOOL_EVENT_FAMILIES,
    key_digest,
    read_proxy_log,
    replay,
)

OUT = PROCESSED / "sec7_multinode"

N_NODES = (1, 2, 4, 8, 16)
RANDOM_SEEDS = (0, 1, 2, 3, 4)
ORGANIZATIONS = ("node_local", "global_sharded", "global_replicated")

E9_ROOT = RAW / "e9_t0_matrix"
LATS_CELLS = ["lats_hotpotqa", "lats_humaneval", "lats_math", "lats_webshop"]
RESPONSE_STREAMS = (("lats_cache", "cache"), ("lats_joint", "joint"))

# Same runaway rule as experiments/05_validity_drift/sec6e_guard_ablation/x2_scan_proxy_runaways.py: flags e.g.
# lats_hotpotqa/cache_r1 (107,654 lines, one key dominates) as not reuse signal.
RUNAWAY_MIN_LINES = 10_000
RUNAWAY_TOP_SHARE = 0.5


# ---------------------------------------------------------------------------
# stable (process/seed independent) hashing for routing + OIT shard ownership
# ---------------------------------------------------------------------------

def stable_hash_u64(text: str) -> int:
    """Python's builtin hash() is salted per-process -- unusable for reproducible node
    assignment. Same blake2b convention as key_digest()/output_fp elsewhere in this repo."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def route_random(sessions: list[str], n_nodes: int, seed: int) -> dict[str, int]:
    rng = random.Random(seed)
    return {s: rng.randrange(n_nodes) for s in sessions}  # sessions must be pre-sorted by the
    # caller so draw order (and hence the result) does not depend on set/dict iteration order.


def route_affinity(group_of: dict[str, str], n_nodes: int) -> dict[str, int]:
    return {session: stable_hash_u64(group) % n_nodes for session, group in group_of.items()}


def owner_of_key(key: str, n_nodes: int) -> int:
    """Which node's OIT shard a given key_digest() string lives on, under global_sharded/
    global_replicated. Independent of routing/placement history -- a fixed function of the key
    alone, as a consistent-hash-sharded key-value store would be."""
    return stable_hash_u64(key) % n_nodes


# ---------------------------------------------------------------------------
# stats + the three organizations
# ---------------------------------------------------------------------------

CORE_FIELDS = [f.name for f in fields(ReplayStats)]


@dataclass
class MultiNodeStats(ReplayStats):
    remote_lookups: int = 0      # OIT shard consultations that left the requesting node
    remote_hits: int = 0         # verified hits whose content had to be fetched remotely
    remote_bytes_moved: int = 0  # output_bytes actually moved across the node interconnect


def core_matches(sim: MultiNodeStats, ref: ReplayStats) -> bool:
    """MultiNodeStats subclasses ReplayStats but dataclass __eq__ is exact-class, so a plain
    == never fires across the two types -- compare the inherited fields by name instead."""
    return all(getattr(sim, f) == getattr(ref, f) for f in CORE_FIELDS)


def simulate_node_local(events: list[ToolEvent], policy: str, node_of: dict[str, int], n_nodes: int) -> MultiNodeStats:
    """(i) node-local OIT: partition the stream by each session's node, preserving each node's
    own relative order, and replay each partition with the real, unmodified replay(). A node
    only ever seeing its own history falls out for free this way -- no new hit/miss logic."""
    buckets: list[list[ToolEvent]] = [[] for _ in range(n_nodes)]
    for ev in events:
        buckets[node_of[ev.task_scope]].append(ev)
    total = MultiNodeStats()
    for bucket in buckets:
        s = replay(bucket, policy)
        for f in CORE_FIELDS:
            setattr(total, f, getattr(total, f) + getattr(s, f))
    # no cross-node traffic is possible under node-local placement, by construction
    return total


def simulate_global(
    events: list[ToolEvent],
    policy: str,
    node_of: dict[str, int],
    n_nodes: int,
    replicate: bool,
) -> MultiNodeStats:
    """(ii)/(iii) global-visibility OIT, sharded by key hash. Same key scheme / hit / verified /
    mismatch rules as replay() (single shared logical cache -- see the cross-N verified_hits
    invariant asserted in run_stream). replicate=False is organization (ii): a hit whose owner
    isn't the reading node always pays a remote fetch. replicate=True is organization (iii): a
    remote hit additionally leaves a replica on the reading node, so a later read of the same
    key from that same node is served locally.
    """
    stats = MultiNodeStats()
    epoch: dict[str, int] = defaultdict(int)
    cache: dict[str, tuple[str, str, str]] = {}
    local_replica: list[set[str]] = [set() for _ in range(n_nodes)] if replicate else []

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
        node = node_of[ev.task_scope]
        e = epoch[ev.task_scope]
        keys = [key_digest(("task", ev.task_scope, ev.tool, ev.input_key, e))]
        if policy == "global" and e == 0:
            keys.append(key_digest(("domain", ev.share_domain, ev.tool, ev.input_key, 0)))

        provider = None
        resolved_key = None
        served_locally = False
        for key in keys:
            local_copy = replicate and key in local_replica[node]
            is_local = local_copy or owner_of_key(key, n_nodes) == node
            if not is_local:
                stats.remote_lookups += 1
            if key in cache:
                provider = cache[key]
                resolved_key = key
                served_locally = is_local
                break  # same short-circuit precedence as replay(): task-key before domain-key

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
            if not served_locally:
                stats.remote_hits += 1
                stats.remote_bytes_moved += ev.output_bytes
                if replicate:
                    local_replica[node].add(resolved_key)
            continue

        if ev.success:
            for key in keys:
                cache[key] = (ev.task_scope, ev.group_id, ev.output_fp)

    return stats


# ---------------------------------------------------------------------------
# response-key stream loading (lats_cache / lats_joint)
# ---------------------------------------------------------------------------

def _is_runaway(rows: list[dict]) -> bool:
    if len(rows) < RUNAWAY_MIN_LINES:
        return False
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r.get("key_sha256")] += 1
    top = max(counts.values()) if counts else 0
    return top / len(rows) >= RUNAWAY_TOP_SHARE


def discover_lats_arms(arm_prefix: str) -> tuple[list[tuple[str, str, Path]], list[dict[str, Any]]]:
    """(cell, rep, path) for the canonical "<arm_prefix>_r<N>" reps of each lats_* cell under
    e9_t0_matrix, plus a manifest of anything a name-match let through but was then dropped for
    being a data-quality runaway. See module docstring for the full exclusion rationale."""
    included: list[tuple[str, str, Path]] = []
    excluded: list[dict[str, Any]] = []
    pat = re.compile(rf"^{re.escape(arm_prefix)}_r\d+$")
    for cell in LATS_CELLS:
        cell_dir = E9_ROOT / cell
        if not cell_dir.is_dir():
            continue
        for rep_dir in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
            if not pat.match(rep_dir.name):
                continue  # archived/failed/debug variant (or a different arm type) -- skip
            path = rep_dir / "proxy_log.jsonl"
            if not path.exists():
                continue
            rows = read_proxy_log(path)
            if not rows:
                continue
            if _is_runaway(rows):
                excluded.append(
                    {
                        "cell": cell, "rep": rep_dir.name, "path": str(path.relative_to(ROOT)),
                        "lines": len(rows),
                        "reason": "runaway (>=10k lines, one key_sha256 >=50% share -- same rule "
                                  "as x2_scan_proxy_runaways.py)",
                    }
                )
                continue
            included.append((cell, rep_dir.name, path))
    return included, excluded


def load_response_stream(workload: str, arm_prefix: str) -> tuple[list[ToolEvent], list[dict[str, Any]]]:
    """One ToolEvent per cacheable proxy request; task_scope=f"{cell}::{rep}" (session = one
    run), group_id=cell (affinity routing keeps a cell's reps together). See module docstring
    for the input_key/output_fp/is_read/is_write mapping and the global wall-clock ordering."""
    included, excluded = discover_lats_arms(arm_prefix)
    manifest: list[dict[str, Any]] = []
    tagged: list[tuple[float, str, str, dict]] = []
    for cell, rep, path in included:
        rows = [r for r in read_proxy_log(path) if r.get("cacheable") and r.get("key_sha256")]
        for row in rows:
            tagged.append((float(row.get("ts") or 0.0), cell, rep, row))
        manifest.append(
            {"stream": workload, "status": "included", "cell": cell, "rep": rep,
             "path": str(path.relative_to(ROOT)), "lines": len(rows), "reason": ""}
        )
    for item in excluded:
        manifest.append({"stream": workload, "status": "excluded", **item})

    tagged.sort(key=lambda t: t[0])  # real chronological order across all reps/cells in this stream
    events: list[ToolEvent] = []
    for _, cell, rep, row in tagged:
        key = str(row["key_sha256"])
        events.append(
            ToolEvent(
                workload=workload,
                task_scope=f"{cell}::{rep}",
                share_domain=f"resp::{cell}",
                tool="llm_response",
                input_key=key,
                output_bytes=int(row.get("response_bytes") or 0),
                elapsed_ms=float(row["elapsed_ms"]) if row.get("elapsed_ms") is not None else None,
                success=(row.get("status") == 200),
                is_read=True,
                is_write=False,
                task_pass=None,
                group_id=cell,
                # key_sha256 IS the content-addressing key -- a hit only ever serves the bytes
                # recorded under an exact key match, so fingerprint==key by construction here.
                output_fp=key,
            )
        )
    return events, manifest


def load_all_streams() -> tuple[dict[str, list[ToolEvent]], list[dict[str, Any]]]:
    streams: dict[str, list[ToolEvent]] = {name: loader() for name, loader in TOOL_EVENT_FAMILIES.items()}
    manifest_rows: list[dict[str, Any]] = []
    for stream_name, arm_prefix in RESPONSE_STREAMS:
        events, manifest = load_response_stream(stream_name, arm_prefix)
        streams[stream_name] = events
        manifest_rows += manifest
    return streams, manifest_rows


# ---------------------------------------------------------------------------
# sweep + sanity check + output
# ---------------------------------------------------------------------------

def n1_sanity_check(streams: dict[str, list[ToolEvent]]) -> None:
    """N=1 must reproduce replay()'s own counters exactly, for all three organizations --
    the task spec's required sanity floor ("assert it") for trusting anything else here."""
    for name, events in streams.items():
        ref = replay(events, "global")
        node_of = {ev.task_scope: 0 for ev in events}  # the only node that exists at N=1
        sims = {
            "node_local": simulate_node_local(events, "global", node_of, 1),
            "global_sharded": simulate_global(events, "global", node_of, 1, False),
            "global_replicated": simulate_global(events, "global", node_of, 1, True),
        }
        for org, sim in sims.items():
            assert core_matches(sim, ref), f"N=1 sanity check failed for {name}/{org}: {sim} vs {ref}"
    print(f"N=1 sanity check ok ({', '.join(streams)}): every organization reproduces replay() exactly.")


def row_from_stats(stream: str, n_nodes: int, routing: str, seed: Any, organization: str,
                    sim: MultiNodeStats, ref: ReplayStats) -> dict[str, Any]:
    verified_rate = 100.0 * sim.verified_hits / sim.read_calls if sim.read_calls else 0.0
    rel_to_n1 = 100.0 * sim.verified_hits / ref.verified_hits if ref.verified_hits else 0.0
    frac_hits_remote = 100.0 * sim.remote_hits / sim.verified_hits if sim.verified_hits else 0.0
    remote_lookups_per_1k = 1000.0 * sim.remote_lookups / sim.read_calls if sim.read_calls else 0.0
    remote_bytes_pct_of_avoided = 100.0 * sim.remote_bytes_moved / sim.avoided_bytes if sim.avoided_bytes else 0.0
    return {
        "stream": stream, "n_nodes": n_nodes, "routing": routing, "seed": seed, "organization": organization,
        "read_calls": sim.read_calls, "verified_hits": sim.verified_hits,
        "verified_hit_rate_pct": round(verified_rate, 3),
        "hit_rate_relative_to_n1_pct": round(rel_to_n1, 3),
        "remote_hits": sim.remote_hits,
        "fraction_hits_remote_pct": round(frac_hits_remote, 3),
        "remote_lookups": sim.remote_lookups,
        "remote_lookups_per_1k_reads": round(remote_lookups_per_1k, 2),
        "remote_bytes_moved": sim.remote_bytes_moved,
        "avoided_bytes": sim.avoided_bytes,
        "avoided_bytes_pct_of_total": round(100.0 * sim.avoided_bytes / sim.total_bytes, 3) if sim.total_bytes else 0.0,
        "remote_bytes_pct_of_avoided": round(remote_bytes_pct_of_avoided, 3),
    }


def run_stream(name: str, events: list[ToolEvent]) -> list[dict[str, Any]]:
    sessions = sorted({ev.task_scope for ev in events})
    group_of: dict[str, str] = {}
    for ev in events:
        group_of.setdefault(ev.task_scope, ev.group_id)
    ref = replay(events, "global")

    rows: list[dict[str, Any]] = []
    for n_nodes in N_NODES:
        trials: list[tuple[str, Any, dict[str, int]]] = []
        if n_nodes == 1:
            trials.append(("random", RANDOM_SEEDS[0], route_random(sessions, 1, RANDOM_SEEDS[0])))
        else:
            for seed in RANDOM_SEEDS:
                trials.append(("random", seed, route_random(sessions, n_nodes, seed)))
        trials.append(("affinity", "-", route_affinity(group_of, n_nodes)))

        for routing, seed_label, node_of in trials:
            for organization in ORGANIZATIONS:
                if organization == "node_local":
                    sim = simulate_node_local(events, "global", node_of, n_nodes)
                else:
                    sim = simulate_global(events, "global", node_of, n_nodes, organization == "global_replicated")
                    # global-visibility organizations never lose a hit to placement -- only
                    # node_local's verified_hits should ever move with N/routing.
                    assert sim.verified_hits == ref.verified_hits, (
                        f"{name}/{organization}/N={n_nodes}/{routing}: expected replay()-equal "
                        f"verified_hits ({ref.verified_hits}), got {sim.verified_hits}"
                    )
                rows.append(row_from_stats(name, n_nodes, routing, seed_label, organization, sim, ref))
    return rows


def summarize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    numeric_fields = [
        "read_calls", "verified_hits", "verified_hit_rate_pct", "hit_rate_relative_to_n1_pct",
        "remote_hits", "fraction_hits_remote_pct", "remote_lookups", "remote_lookups_per_1k_reads",
        "remote_bytes_moved", "avoided_bytes", "avoided_bytes_pct_of_total", "remote_bytes_pct_of_avoided",
    ]
    groups: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in raw_rows:
        groups[(r["stream"], r["n_nodes"], r["routing"], r["organization"])].append(r)

    out: list[dict[str, Any]] = []
    for (stream, n_nodes, routing, organization), items in sorted(groups.items()):
        agg: dict[str, Any] = {
            "stream": stream, "n_nodes": n_nodes, "routing": routing, "organization": organization,
            "n_trials": len(items),
        }
        for f in numeric_fields:
            vals = [it[f] for it in items]
            agg[f] = round(sum(vals) / len(vals), 3)
        rates = [it["verified_hit_rate_pct"] for it in items]
        agg["verified_hit_rate_pct_min"] = round(min(rates), 3)
        agg["verified_hit_rate_pct_max"] = round(max(rates), 3)
        out.append(agg)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    streams, manifest_rows = load_all_streams()

    n1_sanity_check(streams)

    raw_rows: list[dict[str, Any]] = []
    for name, events in streams.items():
        raw_rows += run_stream(name, events)
    summary_rows = summarize_rows(raw_rows)

    write_csv(OUT / "x9_multinode_raw.csv", raw_rows)
    write_csv(OUT / "x9_multinode_summary.csv", summary_rows)
    write_csv(
        OUT / "x9_multinode_response_stream_manifest.csv", manifest_rows,
        fieldnames=["stream", "status", "cell", "rep", "path", "lines", "reason"],
    )
    print(f"wrote {len(raw_rows)} raw rows, {len(summary_rows)} summary rows -> {OUT}")

    print("\n--- affinity routing, verified_hit_rate_pct (rel. to N=1 in parens) ---")
    for r in summary_rows:
        if r["routing"] != "affinity":
            continue
        print(
            f"{r['stream']:32s} N={r['n_nodes']:2d} {r['organization']:18s} "
            f"hit_rate={r['verified_hit_rate_pct']:6.2f}% (rel_N1={r['hit_rate_relative_to_n1_pct']:6.2f}%) "
            f"remote_hits={r['fraction_hits_remote_pct']:6.2f}% remote_lookups/1k={r['remote_lookups_per_1k_reads']:7.2f} "
            f"remote_bytes_pct_of_avoided={r['remote_bytes_pct_of_avoided']:6.2f}%"
        )


if __name__ == "__main__":
    main()
