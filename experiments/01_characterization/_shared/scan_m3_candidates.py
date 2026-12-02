#!/usr/bin/env python3
"""Candidate scan for the pressure->reuse-loss figure: looks through newer OIT traces for
pressure-sensitive (hit% loss >= 20pp going from capacity 1% down, curve monotonically
decaying) compiler x benchmark combinations.

Parser: reuses tool_reuse_replay.load_agentbench()'s own rule for mapping codex LATS
observe events (agentbench_object_trace_v1 schema: kind=='tool' & not
is_finish_or_reset, input_digest/output_digest/output_bytes/elapsed_s, the sample_key
fallback chain) to ToolEvent, with only the path parameterized. The original hardcoded
workload/share_domain from the directory name (the legacy schema had no agent_key); newer
traces carry agent_key (policy_workload) directly on the event itself, so that is used to
split/pool (policy, workload) cells directly.

Simulator: calls placement_sim.unique_footprint()/simulate() as-is for a single-tier
(DRAM) capacity sweep -- the same 9 fractions as b1_capacity_curve.csv (the file the
pressure figure reads, built by experiments/01_characterization/fig07_memory_pressure/m3.py).

identity_hits (capacity-independent, OIT) is constant across the whole capacity_frac
range, so hit_at_100pct (=frac 1.0's resident_hit_pct) IS the "identity-only hit%", and
hit_at_100pct - hit_at_Xpct == evicted_identity_pct(frac=X) (= the "known reuse lost to
recompute" the pressure figure draws) is mathematically the same quantity -- both are
written to the curve CSV.

Output (under TEMP/m3_candidate_scan/ only -- the figure itself is untouched):
  m3_candidate_scan.csv        - per (source, agent, workload) summary of 100%/1% hit and loss
  m3_candidate_scan_curve.csv  - the full per-fraction curve for each of those combinations
                                 (same columns as b1_capacity_curve.csv)
  m3_candidate_shortlist.md    - candidates that passed the threshold

"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW, TEMP  # noqa: E402
from common.placement_sim import simulate, unique_footprint  # noqa: E402
from common.tool_reuse_replay import ToolEvent  # noqa: E402

# Not one of this repository's named figure outputs (m3.py only imports
# load_object_trace_group() from here) -- this CLI's own output is a standalone
# diagnostic, so it writes under TEMP rather than under results/processed/.
OUT = TEMP / "m3_candidate_scan"
EXISTING_B1_CURVE = TEMP / "placement_sim" / "b1_capacity_curve.csv"

# Same fraction sweep as b1_capacity_curve.csv (the file the pressure figure reads) --
# see placement_sim.py main().
CAPACITY_FRACS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)

# Threshold: a candidate if the 100%->1% hit% loss at capacity 1% is at least this many
# percentage points AND the curve decays monotonically.
LOSS_THRESHOLD_PP = 20.0
JUDGE_FRAC = 0.01

# (source_label, glob_pattern, run_dir_from)
#   run_dir_from="stem"        : a single file -- agent_key + sample alone already separate cells
#   run_dir_from="grandparent" : <run_dir>/observe/*.events.jsonl layout -- needs the file's
#                                 (seed's) own run_dir
SOURCES: list[tuple[str, str, str]] = [
    (
        "unified_matrix_14b",
        str(RAW / "unified_matrix_14b" / "P_Object_observe_raw.events.jsonl"),
        "stem",
    ),
    (
        "agentbench_policies_pooled",
        str(RAW / "agentbench_policies" / "b2_14b_*_s*" / "observe" / "results.events.jsonl"),
        "grandparent",
    ),
    (
        "unified_energy_pairs",
        str(RAW / "unified_energy_pairs" / "*" / "observe" / "*.events.jsonl"),
        "grandparent",
    ),
]


def load_object_trace_group(glob_pattern: str, run_dir_from: str) -> dict[str, list[ToolEvent]]:
    """Reuses tool_reuse_replay.load_agentbench()'s own filter/field mapping (kind=='tool' &
    not is_finish_or_reset; input_digest/output_digest/output_bytes/elapsed_s; sample_key ->
    question_digest -> "unknown" fallback), parameterized by path. Returns events grouped by
    agent_key (an agentbench_object_trace_v1 schema field).
    """
    by_agent: dict[str, list[ToolEvent]] = {}
    for path_str in sorted(glob.glob(glob_pattern)):
        path = Path(path_str)
        run_dir = path.stem if run_dir_from == "stem" else path.parents[1].name
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") != "tool" or row.get("is_finish_or_reset"):
                continue
            agent_key = str(row.get("agent_key") or "unknown")
            sample = row.get("sample_key") or row.get("question_digest") or "unknown"
            task_scope = f"{agent_key}::{run_dir}::{sample}"
            events = by_agent.setdefault(agent_key, [])
            events.append(
                ToolEvent(
                    workload=agent_key,
                    task_scope=task_scope,
                    share_domain=f"ab::{agent_key}",  # cross-task epoch-0 sharing is legal only within the same agent_key
                    tool=str(row.get("name", "search")),
                    input_key=str(row["input_digest"]),
                    output_bytes=int(row.get("output_bytes") or 0),
                    elapsed_ms=float(row.get("elapsed_s") or 0.0) * 1000.0,
                    success=True,  # same as the original: the trace carries no success flag -- assumed all-success (documented as a limitation)
                    is_read=True,
                    is_write=False,
                    task_pass=None,
                    group_id=f"ab::{sample}",
                    output_fp=str(row.get("output_digest", "")),
                )
            )
    return by_agent


def capacity_curve(events: list[ToolEvent]) -> list[dict[str, Any]]:
    """Same logic as placement_sim.py main()'s single-tier (DRAM) capacity sweep."""
    fp = unique_footprint(events)
    rows = []
    for frac in CAPACITY_FRACS:
        cap = max(int(fp * frac), 1)  # no floor -- same convention as elsewhere (a 4096-byte floor would be a small-footprint artifact here)
        s = simulate(events, [("DRAM", cap)])
        reads = s["reads"]
        rows.append(
            {
                "footprint_bytes": fp,
                "capacity_frac": frac,
                "capacity_bytes": cap,
                "reads": reads,
                "resident_hit_pct": round(100 * s["resident_hits"] / reads, 2) if reads else 0.0,
                "evicted_identity_pct": round(100 * s["evicted_identity_hits"] / reads, 2) if reads else 0.0,
                "avoided_bytes_pct": round(100 * s["avoided_bytes"] / s["total_bytes"], 2) if s["total_bytes"] else 0.0,
            }
        )
    return rows


def is_monotonic_nondecreasing(values: list[float]) -> bool:
    return all(a <= b + 1e-9 for a, b in zip(values, values[1:]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    for source, pattern, run_dir_from in SOURCES:
        matched = sorted(glob.glob(pattern))
        print(f"=== source={source} ===")
        print(f"  pattern={pattern}")
        print(f"  matched_files={len(matched)}")
        if not matched:
            print("  (no files matched -- skipped)")
            continue
        by_agent = load_object_trace_group(pattern, run_dir_from)
        print(f"  agent_key cells found: {len(by_agent)} -> {sorted(by_agent)}")
        for agent_key in sorted(by_agent):
            events = by_agent[agent_key]
            if not events:
                continue
            agent, _, workload = agent_key.partition("_")
            if not workload:
                workload = "unknown"
            curve = capacity_curve(events)
            for pt in curve:
                curve_rows.append(
                    {"source": source, "agent_key": agent_key, "agent": agent, "workload": workload, **pt}
                )
            by_frac = {pt["capacity_frac"]: pt["resident_hit_pct"] for pt in curve}
            hit_100 = by_frac[1.0]
            hit_1 = by_frac[JUDGE_FRAC]
            loss_1 = round(hit_100 - hit_1, 2)
            monotonic = is_monotonic_nondecreasing([pt["resident_hit_pct"] for pt in curve])
            candidate = loss_1 >= LOSS_THRESHOLD_PP and monotonic
            summary_rows.append(
                {
                    "source": source,
                    "agent": agent,
                    "workload": workload,
                    "agent_key": agent_key,
                    "n_events": len(events),
                    "footprint_bytes": curve[0]["footprint_bytes"],
                    "hit_at_100pct": hit_100,
                    "hit_at_1pct": hit_1,
                    "loss_at_1pct": loss_1,
                    "monotonic_decay": monotonic,
                    "pressure_sensitive_candidate": candidate,
                }
            )
            print(
                f"  {agent_key:22s} n_events={len(events):5d} footprint={curve[0]['footprint_bytes']:8d}B "
                f"hit100%={hit_100:6.2f}% hit1%={hit_1:6.2f}% loss={loss_1:6.2f}pp "
                f"monotonic={str(monotonic):5s} candidate={candidate}"
            )

    if not summary_rows:
        print("no eligible tool events found in any source -- nothing to write")
        return

    summary_csv = args.out_dir / "m3_candidate_scan.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "source", "agent", "workload", "agent_key", "n_events", "footprint_bytes",
            "hit_at_100pct", "hit_at_1pct", "loss_at_1pct", "monotonic_decay", "pressure_sensitive_candidate",
        ]
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nwrote {summary_csv} ({len(summary_rows)} rows)")

    curve_csv = args.out_dir / "m3_candidate_scan_curve.csv"
    with curve_csv.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "source", "agent_key", "agent", "workload", "footprint_bytes", "capacity_frac", "capacity_bytes",
            "reads", "resident_hit_pct", "evicted_identity_pct", "avoided_bytes_pct",
        ]
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(curve_rows)
    print(f"wrote {curve_csv} ({len(curve_rows)} rows)")

    # --- sanity check: LATS x hotpotqa (this scan's source) vs the existing
    #     b1_capacity_curve.csv's agentbench_lats_14b row (~67.7% flat) ---
    print("\n=== sanity check: LATS x hotpotqa vs existing b1_capacity_curve.csv[agentbench_lats_14b] ===")
    if EXISTING_B1_CURVE.exists():
        with EXISTING_B1_CURVE.open(encoding="utf-8") as fh:
            existing = [r for r in csv.DictReader(fh) if r["workload"] == "agentbench_lats_14b"]
        if existing:
            fracs = ", ".join(f"{r['capacity_frac']}={r['resident_hit_pct']}%" for r in existing)
            print(f"  existing agentbench_lats_14b: footprint={existing[0]['footprint_bytes']}B  {fracs}")
        else:
            print("  existing b1_capacity_curve.csv has no agentbench_lats_14b row")
    else:
        print(f"  {EXISTING_B1_CURVE} not found -- skipped")
    for row in summary_rows:
        if row["agent"] == "lats" and row["workload"] == "hotpotqa":
            print(
                f"  new [{row['source']}] {row['agent_key']}: footprint={row['footprint_bytes']}B "
                f"hit100%={row['hit_at_100pct']}% hit1%={row['hit_at_1pct']}% loss={row['loss_at_1pct']}pp"
            )

    # --- shortlist markdown ---
    candidates = [r for r in summary_rows if r["pressure_sensitive_candidate"]]
    shortlist_md = args.out_dir / "m3_candidate_shortlist.md"
    lines = [
        "# Pressure-sensitive compiler x benchmark candidate shortlist",
        "",
        f"Threshold: at capacity_frac={JUDGE_FRAC}, the 100%->1% hit% loss is >= {LOSS_THRESHOLD_PP:.0f}pp, "
        "and the curve decays monotonically (hit% never increases as capacity shrinks).",
        "",
        "Reference point (tau_historical, from the existing b1_placement_sim/b1_capacity_curve.csv): "
        "footprint 605KB, hit% 79.4% (frac=1.0) -> 11.4% (frac=0.001), monotonic decay.",
        "",
    ]
    if candidates:
        lines.append("| source | agent | workload | n_events | footprint_bytes | hit@100% | hit@1% | loss@1% |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in sorted(candidates, key=lambda r: -r["loss_at_1pct"]):
            lines.append(
                f"| {r['source']} | {r['agent']} | {r['workload']} | {r['n_events']} | {r['footprint_bytes']} | "
                f"{r['hit_at_100pct']}% | {r['hit_at_1pct']}% | {r['loss_at_1pct']}pp |"
            )
    else:
        lines.append(f"(no combination passed the threshold -- out of all {len(summary_rows)} combinations, even "
                      f"the largest loss_at_1pct falls short of {LOSS_THRESHOLD_PP:.0f}pp. The full ranking below "
                      f"is for reference.)")
    lines.append("")

    # Whether or not there are candidates, keep a full reference ranking by loss_at_1pct.
    lines.append("## Full ranking (descending loss_at_1pct, for reference)")
    lines.append("")
    lines.append("| source | agent | workload | n_events | footprint_bytes | hit@100% | hit@1% | loss@1% | monotonic | candidate |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(summary_rows, key=lambda r: -r["loss_at_1pct"]):
        lines.append(
            f"| {r['source']} | {r['agent']} | {r['workload']} | {r['n_events']} | {r['footprint_bytes']} | "
            f"{r['hit_at_100pct']}% | {r['hit_at_1pct']}% | {r['loss_at_1pct']}pp | "
            f"{r['monotonic_decay']} | {r['pressure_sensitive_candidate']} |"
        )
    lines.append("")
    lines.append(f"The full combination table is in `{summary_csv.name}`; the per-fraction curve is in `{curve_csv.name}`.")
    shortlist_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {shortlist_md} ({len(candidates)} candidates)")


if __name__ == "__main__":
    main()
