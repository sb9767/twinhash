#!/usr/bin/env python3
"""x7 step 4: for each trace-derived stream, compare every LOOKUP's (hit,
tier) against run_b1_placement_sim's own residency answer at that same
point, recorded by x7_trace_to_ops.py into <tag>.lookup_meta.csv (columns:
op_index, fp, sw_hit, sw_tier, golden_hit, golden_tier, golden_state).

golden_hit/golden_tier were produced by literally driving the golden model
(x7_opt_golden_model.OptPlacementTableModel), and step 3 (x7_compare_
responses.py) already proves the RTL matches that same golden model on every
one of these streams with zero mismatches -- so comparing against the golden
model's answer here is equivalent to comparing against the RTL's, without
re-parsing the RTL dump.

Divergences are bucketed into the mechanisms found while building the
streams (see x7_trace_to_ops.py's derive() comments): the RTL's 2048-entry/
8-way/256-set capacity is a *different shape* of bound than the software
model's per-tier byte capacity, and can end up either more OR less generous
for a given fingerprint:
  sw_hit & golden_miss  -- the RTL's per-set (8-way) pressure evicted this
                            entry via PLRU even though the software tier's
                            byte budget still had room for it (set conflict).
  sw_miss & golden_hit  -- the RTL still holds an entry the software model
                            already gave up on: either (a) the object's byte
                            size exceeds even the software model's bottom
                            tier capacity so it was *never admitted* there at
                            all (the RTL has no notion of "too big"), or
                            (b) the RTL's refcount protection blocked an
                            EVICT/DEMOTE the software model performed
                            unconditionally (visible as golden_err on the
                            corresponding EVICT/DEMOTE op, not on the LOOKUP
                            itself -- cross-referenced here via the .golden_rsp.csv).
  both hit, tier differs -- rare; usually a downstream symptom of an earlier
                            divergence already having desynced the two.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import TEMP  # noqa: E402

STREAMS_DIR_DEFAULT = TEMP / "x7_rtl_streams"


def check_one(tag: str, streams_dir: Path) -> dict:
    meta_path = streams_dir / f"{tag}.lookup_meta.csv"
    rsp_path = streams_dir / f"{tag}.golden_rsp.csv"
    ops_path = streams_dir / f"{tag}.ops"

    with open(rsp_path, newline="", encoding="ascii") as fh:
        rsp_rows = list(csv.DictReader(fh))

    # Any EVICT/DEMOTE op that errored (blocked by the RTL's refcount
    # protection, or a wrong-state hit) means the RTL kept an entry the
    # software model just tried to remove -- record which fingerprints these
    # are so LOOKUP divergences can be attributed to this mechanism.
    blocked_removal_fps = set()
    with open(ops_path, encoding="ascii") as fh:
        for idx, line in enumerate(fh):
            op, fp_hex = line.split()[0], line.split()[1]
            if int(op, 16) in (5, 6) and rsp_rows[idx]["err"] == "1":  # DEMOTE, EVICT
                blocked_removal_fps.add(fp_hex)

    n = agree_hit = agree_tier = 0
    sw_hit_golden_miss = sw_miss_golden_hit = sw_miss_golden_hit_blocked = 0
    both_hit_tier_diff = 0
    with open(meta_path, newline="", encoding="ascii") as fh:
        for row in csv.DictReader(fh):
            n += 1
            sw_hit = row["sw_hit"] == "1"
            golden_hit = row["golden_hit"] == "1"
            if sw_hit == golden_hit:
                agree_hit += 1
                if sw_hit and row["sw_tier"] == row["golden_tier"]:
                    agree_tier += 1
                elif sw_hit:
                    both_hit_tier_diff += 1
            elif sw_hit and not golden_hit:
                sw_hit_golden_miss += 1
            else:
                sw_miss_golden_hit += 1
                if row["fp"] in blocked_removal_fps:
                    sw_miss_golden_hit_blocked += 1

    return dict(
        tag=tag, n_lookups=n, agree_hit=agree_hit, agree_tier=agree_tier,
        both_hit_tier_diff=both_hit_tier_diff,
        sw_hit_golden_miss=sw_hit_golden_miss,
        sw_miss_golden_hit=sw_miss_golden_hit,
        sw_miss_golden_hit_blocked_removal=sw_miss_golden_hit_blocked,
        sw_miss_golden_hit_never_admitted=sw_miss_golden_hit - sw_miss_golden_hit_blocked,
        divergence_pct=round(100.0 * (n - agree_hit) / n, 2) if n else 0.0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams-dir", type=Path, default=STREAMS_DIR_DEFAULT)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    args = ap.parse_args()

    rows = [check_one(tag, args.streams_dir) for tag in args.tags]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="ascii") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for r in rows:
        print(f"{r['tag']:38s} lookups={r['n_lookups']:6d} agree={r['agree_hit']:6d} "
              f"({100 - r['divergence_pct']:5.1f}%) sw_hit/golden_miss={r['sw_hit_golden_miss']:4d} "
              f"sw_miss/golden_hit={r['sw_miss_golden_hit']:4d} "
              f"(blocked_removal={r['sw_miss_golden_hit_blocked_removal']:3d}, "
              f"never_admitted={r['sw_miss_golden_hit_never_admitted']:3d}) "
              f"tier_diff={r['both_hit_tier_diff']:3d}")


if __name__ == "__main__":
    main()
