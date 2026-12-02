#!/usr/bin/env python3
"""OIT identity growth and long-running scalability.

Produces (under results/processed/fig09_oit_entries/, the OIT-capacity figure of
experiments/06_oit_scaling):
  identity_growth.csv -- per family x policy: identities created per session (mean/p95/max),
    cumulative identities when every session is concatenated into one long-running stream
    WITHOUT retirement (nothing ever evicted -- matches the live OIT's actual behavior, its
    native directory_ map is never erased/cleared) vs. WITH session retirement (task-scoped
    keys dropped when their session ends; domain/cross-task-shared keys kept), each
    expressed both as entry counts and as bytes under the OIT_ENTRY_BYTES assumption (see
    scope/g3g5_common.py), plus the OPT-side peak distinct resident fingerprints per session
    compared against the 2048-entry/8-way RTL placement table.
  oit_lru_cap.csv -- same families, policy='global' only (same_task never touches the
    shared/domain cache, so an LRU cap on it is a no-op there by construction),
    verified-hit-rate and cross-task-byte-share loss vs. an unbounded domain cache at cap in
    {50,100,200,400,750,1000,4000,16000,64000,unbounded}. The first four are supplementary
    (below the originally requested 1K-64K range) -- added because, at this corpus's measured
    scale, every family's domain-cache population turns out to be at or under ~750 entries,
    so the whole 1K-64K range shows zero loss for everyone; the smaller sizes are what
    actually locates the knee.

Read-only w.r.t. every existing file; this script only writes the two CSVs above via the csv
module (matching common.tool_reuse_replay's own output style, no pandas).

"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 02_reuse_e2e/ (for `scope` as a package)
from common.paths import PROCESSED  # noqa: E402
from scope.g3g5_common import (  # noqa: E402
    OIT_ENTRY_BYTES,
    OPT_ENTRIES,
    TOOL_EVENT_FAMILIES,
    ToolEvent,
    e9_streaming_proxy_paths,
    mean,
    percentile,
    read_proxy_log,
    replay_capped,
    self_check_replay_capped,
    session_identity_counts,
)

OUT = PROCESSED / "fig09_oit_entries"

CAPS = [50, 100, 200, 400, 750, 1000, 4000, 16000, 64000, None]


def load_response_identities() -> list[ToolEvent]:
    """Response-cache identities modeled as ToolEvent so the same session_identity_counts()/
    replay_capped() machinery (built for tool identities) applies unchanged.

    Canonical source: RAW/e9_t0_matrix_streaming/<cell>/cache_r{1,2}/proxy_log.jsonl -- the
    streaming-capable T0 proxy's single-trajectory cells, 2 reps each (see
    e9_streaming_proxy_paths() docstring for why this beats the pre-fix e9_t0_matrix and the
    1-rep-only llm_trace_replay/replay_on* as the growth-across-sessions source). Rows with
    cache_result=='disabled'/'not_cacheable' or an empty key (every 'off'-mode row, per the
    module's own caveat) are excluded by the cacheable-and-nonempty-key filter below.

    task_scope = one rep (= one session); share_domain is a single constant shared by every
    cell/rep (one shared reverse-proxy key space -- the realistic long-running-service
    framing this experiment asks about); group_id = the cell (so a rep2-repeats-rep1 hit
    within the same cell is "cross_retrial" = a re-run of the same eval, and a cross-cell
    hit, essentially never observed since prompts differ, would be "cross_group"). No write
    events: an LLM completion never mutates the proxy's key space, so epoch stays 0 and every
    key is domain-eligible. output_fp := key_sha256 itself -- this proxy caches by exact
    request-hash and serves back the literally-recorded response, so a key match already IS
    a content match (no separate fingerprint-verification step the way tool replay needs one
    for non-deterministic tools).
    """
    events: list[ToolEvent] = []
    for cell, rep, path in e9_streaming_proxy_paths():
        session = f"resp::{cell}::{rep}"
        for row in read_proxy_log(path):
            key = row.get("key_sha256")
            if not row.get("cacheable") or not key:
                continue
            events.append(
                ToolEvent(
                    workload="response_cache_single_traj",
                    task_scope=session,
                    share_domain="resp::all",
                    tool="llm_response",
                    input_key=key,
                    output_bytes=int(row.get("response_bytes") or 0),
                    elapsed_ms=None,
                    success=True,
                    is_read=True,
                    is_write=False,
                    task_pass=None,
                    group_id=f"resp::{cell}",
                    output_fp=key,
                )
            )
    return events


FAMILIES: dict[str, "list[ToolEvent]"] = {}


def families() -> dict[str, list[ToolEvent]]:
    if not FAMILIES:
        for name, loader in TOOL_EVENT_FAMILIES.items():
            FAMILIES[name] = loader()
        FAMILIES["response_cache_single_traj"] = load_response_identities()
    return FAMILIES


def build_identity_growth() -> list[dict]:
    rows = []
    for name, events in families().items():
        for policy in ("same_task", "global"):
            order, new_task, new_domain, resident_fp = session_identity_counts(events, policy)
            n_sessions = len(order)
            per_session_total = [new_task.get(s, 0) + new_domain.get(s, 0) for s in order]
            cumulative_no_retirement = sum(per_session_total)

            running_domain = 0
            peak_with_retirement = 0
            for s in order:
                running_domain += new_domain.get(s, 0)
                live_now = new_task.get(s, 0) + running_domain
                peak_with_retirement = max(peak_with_retirement, live_now)

            fp_counts = [len(resident_fp.get(s, ())) for s in order]
            n_exceed_2048 = sum(1 for c in fp_counts if c > OPT_ENTRIES)

            rows.append(
                {
                    "family": name,
                    "policy": policy,
                    "n_sessions": n_sessions,
                    "identities_per_session_mean": round(mean(per_session_total), 2),
                    "identities_per_session_p95": percentile(per_session_total, 95),
                    "identities_per_session_max": max(per_session_total) if per_session_total else 0,
                    "cumulative_identities_no_retirement": cumulative_no_retirement,
                    "cumulative_identities_with_session_retirement_peak": peak_with_retirement,
                    "oit_entry_bytes_assumption": OIT_ENTRY_BYTES,
                    "bytes_no_retirement": cumulative_no_retirement * OIT_ENTRY_BYTES,
                    "bytes_with_session_retirement_peak": peak_with_retirement * OIT_ENTRY_BYTES,
                    "opt_resident_fp_per_session_mean": round(mean(fp_counts), 2),
                    "opt_resident_fp_per_session_p95": percentile(fp_counts, 95),
                    "opt_resident_fp_per_session_max": max(fp_counts) if fp_counts else 0,
                    "opt_entries_rtl": OPT_ENTRIES,
                    "n_sessions_exceeding_opt_2048": n_exceed_2048,
                }
            )
    return rows


def build_lru_cap() -> list[dict]:
    rows = []
    for name, events in families().items():
        baseline = replay_capped(events, "global", None)
        baseline_hit_pct = 100.0 * baseline.verified_hits / baseline.read_calls if baseline.read_calls else 0.0
        baseline_xgroup_pct = (
            100.0 * baseline.cross_group_bytes / baseline.total_bytes if baseline.total_bytes else 0.0
        )
        for cap in CAPS:
            s = replay_capped(events, "global", cap)
            hit_pct = 100.0 * s.verified_hits / s.read_calls if s.read_calls else 0.0
            xgroup_pct = 100.0 * s.cross_group_bytes / s.total_bytes if s.total_bytes else 0.0
            rows.append(
                {
                    "family": name,
                    "domain_cap": cap if cap is not None else "unbounded",
                    "read_calls": s.read_calls,
                    "verified_hits": s.verified_hits,
                    "verified_hit_pct_of_reads": round(hit_pct, 2),
                    "hit_pct_loss_pp_vs_unbounded": round(baseline_hit_pct - hit_pct, 3),
                    "cross_group_bytes_pct": round(xgroup_pct, 2),
                    "cross_group_bytes_pct_loss_pp_vs_unbounded": round(baseline_xgroup_pct - xgroup_pct, 3),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    self_check_replay_capped()  # replay_capped(None) must equal replay() before we trust it
    growth_rows = build_identity_growth()
    cap_rows = build_lru_cap()
    write_csv(OUT / "identity_growth.csv", growth_rows)
    write_csv(OUT / "oit_lru_cap.csv", cap_rows)

    for r in growth_rows:
        print(
            f"{r['family']:32s} {r['policy']:9s} sessions={r['n_sessions']:5d} "
            f"per_session(mean/p95/max)={r['identities_per_session_mean']:.1f}/"
            f"{r['identities_per_session_p95']:.0f}/{r['identities_per_session_max']:d} "
            f"cumulative(no_ret/with_ret_peak)={r['cumulative_identities_no_retirement']}/"
            f"{r['cumulative_identities_with_session_retirement_peak']} "
            f"opt_fp(mean/max)={r['opt_resident_fp_per_session_mean']:.1f}/{r['opt_resident_fp_per_session_max']}"
        )
    print()
    for r in cap_rows:
        if r["family"] != "tau_historical":
            continue
        print(
            f"tau cap={str(r['domain_cap']):10s} verified_hit%={r['verified_hit_pct_of_reads']:6.2f} "
            f"(loss {r['hit_pct_loss_pp_vs_unbounded']:+.3f}pp) xgroup_bytes%={r['cross_group_bytes_pct']:6.2f} "
            f"(loss {r['cross_group_bytes_pct_loss_pp_vs_unbounded']:+.3f}pp)"
        )


if __name__ == "__main__":
    main()
