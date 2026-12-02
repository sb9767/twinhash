#!/usr/bin/env python3
"""Capacity-constrained, multi-tier object-cache simulator (feeds the placement/capacity
figures; no GPU needed).

Reuses tool_reuse_replay's legality rules (read-only + epoch + output-fingerprint
verification) as-is, but additionally caps the object table's **resident byte capacity**
and evicts with LRU, measuring two things:

1. Single-tier capacity sweep: how hit rate / avoided bytes saturate as capacity grows.
2. Tier placement: which tier a hit lands in, across DRAM/CXL/NVMe tier configurations.
   - An object evicted from a higher tier demotes to the next one down (exclusive), and a
     hit promotes it back to the top tier.
   - Mirrors the paper's OIT/OPT distinction: identity (the directory of what output a key
     maps to) is kept forever; only **byte residency** is capacity-limited. An identity hit
     whose bytes have been evicted from every tier is counted as a miss (re-executed) --
     this is the reason OPT exists on top of OIT.

Fetch-cost parameters (standard literature values; the paper presents these as a
sensitivity analysis, not a measurement):
  DRAM: 0.2 us + bytes/25 GB/s | CXL: 0.6 us + bytes/12 GB/s | NVMe: 80 us + bytes/3 GB/s
Re-execution cost = the trace's own measured elapsed_ms (only for workloads that have one;
tau is reported in call counts and bytes only).

"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/
from common.paths import TEMP  # noqa: E402
from common.tool_reuse_replay import (  # noqa: E402
    AGENTFLOW_E1_TRACE,
    ToolEvent,
    key_digest,
    load_agentbench,
    load_agentflow,
    load_tau,
)

TIER_PARAMS = {
    # (base_latency_us, GB/s)
    "DRAM": (0.2, 25.0),
    "CXL": (0.6, 12.0),
    "NVMe": (80.0, 3.0),
}


def fetch_us(tier: str, nbytes: int) -> float:
    base, gbps = TIER_PARAMS[tier]
    return base + nbytes / (gbps * 1e3)  # bytes / (GB/s) = ns -> /1e3 = us


class TieredStore:
    """Exclusive-tier LRU: an object evicted from a tier demotes to the next one down; a
    hit promotes it back to the top tier."""

    def __init__(self, tiers: list[tuple[str, float]]):  # (name, capacity_bytes; inf is allowed)
        self.tiers = tiers
        self.lru: list[OrderedDict[str, int]] = [OrderedDict() for _ in tiers]  # key -> bytes
        self.used = [0] * len(tiers)

    def _remove(self, key: str) -> None:
        for level, table in enumerate(self.lru):
            if key in table:
                self.used[level] -= table.pop(key)
                return

    def _evict_into(self, level: int, key: str, nbytes: int) -> None:
        if level >= len(self.tiers):
            return  # dropped -- evicted from even the lowest tier
        name, cap = self.tiers[level]
        if nbytes > cap:
            self._evict_into(level + 1, key, nbytes)  # an object bigger than this tier skips straight down
            return
        while self.used[level] + nbytes > cap and self.lru[level]:
            old_key, old_bytes = self.lru[level].popitem(last=False)
            self.used[level] -= old_bytes
            self._evict_into(level + 1, old_key, old_bytes)
        self.lru[level][key] = nbytes
        self.used[level] += nbytes

    def insert(self, key: str, nbytes: int) -> None:
        # the same content (fp) can reappear from a different input -- remove any existing
        # resident copy before reinserting, to avoid double-counting capacity
        self._remove(key)
        self._evict_into(0, key, nbytes)

    def find(self, key: str) -> tuple[int, int] | None:
        """Returns (tier_level, bytes); a hit promotes the object back to the top tier."""
        for level, table in enumerate(self.lru):
            if key in table:
                nbytes = table.pop(key)
                self.used[level] -= nbytes
                self._evict_into(0, key, nbytes)
                return level, nbytes
        return None


def simulate(events: list[ToolEvent], tiers: list[tuple[str, float]]) -> dict[str, Any]:
    """Same legality/verification rules as tool_reuse_replay.replay(), plus
    capacity-limited byte residency."""
    epoch: dict[str, int] = defaultdict(int)
    identity: dict[str, str] = {}  # key_digest -> output_fp (unlimited -- OIT)
    store = TieredStore(tiers)
    stats: dict[str, Any] = {
        "reads": 0,
        "identity_hits": 0,
        "resident_hits": 0,
        "evicted_identity_hits": 0,  # known, but bytes are gone -> re-executed (why OPT exists)
        "mismatch_hits": 0,
        "tier_hits": defaultdict(int),
        "tier_bytes": defaultdict(int),
        "avoided_bytes": 0,
        "avoided_ms": 0.0,
        "fetch_us_total": 0.0,
        "total_bytes": 0,
        "total_ms": 0.0,
    }
    for ev in events:
        stats["total_bytes"] += ev.output_bytes
        if ev.elapsed_ms is not None:
            stats["total_ms"] += ev.elapsed_ms
        if ev.is_write:
            epoch[ev.task_scope] += 1
            continue
        if not ev.is_read:
            continue
        stats["reads"] += 1
        e = epoch[ev.task_scope]
        keys = [key_digest(("task", ev.task_scope, ev.tool, ev.input_key, e))]
        if e == 0:
            keys.append(key_digest(("domain", ev.share_domain, ev.tool, ev.input_key, 0)))
        # identity (OIT): key -> content fp. residency (OPT): fp -> bytes (the object is
        # the content; the key is just its name)
        hit_key = next((k for k in keys if k in identity), None)
        if hit_key is not None:
            if identity[hit_key] != ev.output_fp:
                stats["mismatch_hits"] += 1
            else:
                stats["identity_hits"] += 1
                loc = store.find(identity[hit_key])
                if loc is None:
                    stats["evicted_identity_hits"] += 1  # known, but not resident -> re-executed
                else:
                    level, nbytes = loc
                    tier = tiers[level][0]
                    stats["resident_hits"] += 1
                    stats["tier_hits"][tier] += 1
                    stats["tier_bytes"][tier] += nbytes
                    stats["avoided_bytes"] += ev.output_bytes
                    stats["fetch_us_total"] += fetch_us(tier, nbytes)
                    if ev.elapsed_ms is not None:
                        stats["avoided_ms"] += ev.elapsed_ms
                    continue
        if ev.success:
            for key in keys:
                identity[key] = ev.output_fp
            store.insert(ev.output_fp, ev.output_bytes)
    return stats


def unique_footprint(events: list[ToolEvent]) -> int:
    seen: dict[str, int] = {}
    for ev in events:
        if ev.is_read and ev.success:
            seen[ev.output_fp] = ev.output_bytes
    return sum(seen.values())


def main() -> None:
    # Not one of this repository's named figure/table outputs (those import simulate()/
    # unique_footprint() directly) -- this CLI is kept only as a standalone diagnostic, so
    # it writes under TEMP rather than under results/processed/.
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=TEMP / "placement_sim")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    workloads = {
        "tau_historical": load_tau(),
        "agentbench_lats_14b": load_agentbench(),
        "agentflow_7b_planner": load_agentflow(
            AGENTFLOW_E1_TRACE, "agentflow_7b_planner", None, None
        ),
    }

    # Single-tier (DRAM) capacity sweep
    cap_rows: list[dict[str, Any]] = []
    for name, events in workloads.items():
        fp = unique_footprint(events)
        for frac in (0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
            cap = max(int(fp * frac), 4096)
            s = simulate(events, [("DRAM", cap)])
            cap_rows.append(
                {
                    "workload": name,
                    "footprint_bytes": fp,
                    "capacity_frac": frac,
                    "capacity_bytes": cap,
                    "reads": s["reads"],
                    "resident_hit_pct": round(100 * s["resident_hits"] / s["reads"], 2),
                    "evicted_identity_pct": round(
                        100 * s["evicted_identity_hits"] / s["reads"], 2
                    ),
                    "avoided_bytes_pct": round(100 * s["avoided_bytes"] / s["total_bytes"], 2),
                }
            )
    with (args.out_dir / "b1_capacity_curve.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cap_rows[0].keys()))
        w.writeheader()
        w.writerows(cap_rows)

    # Tier-configuration comparison (DRAM 5% / CXL 25% / NVMe unlimited, relative to
    # footprint, vs all-DRAM)
    tier_rows: list[dict[str, Any]] = []
    for name, events in workloads.items():
        fp = unique_footprint(events)
        configs = {
            "all_DRAM": [("DRAM", float("inf"))],
            "tiered_5_25": [("DRAM", fp * 0.05), ("CXL", fp * 0.25), ("NVMe", float("inf"))],
            "tiered_1_10": [("DRAM", fp * 0.01), ("CXL", fp * 0.10), ("NVMe", float("inf"))],
        }
        for cfg_name, tiers in configs.items():
            s = simulate(events, tiers)
            tier_rows.append(
                {
                    "workload": name,
                    "config": cfg_name,
                    "reads": s["reads"],
                    "resident_hit_pct": round(100 * s["resident_hits"] / s["reads"], 2),
                    "hits_DRAM": s["tier_hits"].get("DRAM", 0),
                    "hits_CXL": s["tier_hits"].get("CXL", 0),
                    "hits_NVMe": s["tier_hits"].get("NVMe", 0),
                    "avg_fetch_us": round(
                        s["fetch_us_total"] / max(s["resident_hits"], 1), 2
                    ),
                    "avoided_bytes_pct": round(100 * s["avoided_bytes"] / s["total_bytes"], 2),
                    "avoided_ms_pct": round(100 * s["avoided_ms"] / s["total_ms"], 2)
                    if s["total_ms"]
                    else 0.0,
                }
            )
    with (args.out_dir / "b1_tiered.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tier_rows[0].keys()))
        w.writeheader()
        w.writerows(tier_rows)

    for row in cap_rows:
        print(
            f"cap_sweep {row['workload']:22s} cap={row['capacity_frac']:>5} "
            f"hit={row['resident_hit_pct']:6.2f}% evicted_id={row['evicted_identity_pct']:5.2f}%"
        )
    for row in tier_rows:
        print(
            f"tiered {row['workload']:22s} {row['config']:12s} hit={row['resident_hit_pct']:6.2f}% "
            f"DRAM/CXL/NVMe={row['hits_DRAM']}/{row['hits_CXL']}/{row['hits_NVMe']} "
            f"avg_fetch={row['avg_fetch_us']:8.2f}us"
        )


if __name__ == "__main__":
    main()
