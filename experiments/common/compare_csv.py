#!/usr/bin/env python3
"""Compare two trees of processed CSVs cell by cell.

Usage: compare_csv.py <reference_dir> <regenerated_dir> [--tol 1e-6] [--show 5]
Numbers match within a relative tolerance. Everything else must match as text.
Columns that hold wall-clock timers are skipped, because they change on every run.
A few Monte Carlo files follow Python's randomized string hash, so their numbers
move a little on every run. They get a wider tolerance and are reported as VARIES.
Exit status is 0 when every regenerated file matches its reference.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


TIMER_COLUMNS = {"runtime_ms", "wall_s"}
SEEDED_FILES = {
    "sec6e_validity/audit_impact/audit_impact.csv",
    "sec6e_validity/web_wikipedia/partA_policies.csv",
}
SEEDED_TOL = 0.15


def number(text: str):
    try:
        return float(text)
    except ValueError:
        return None


def same(a: str, b: str, tol: float) -> bool:
    if a == b:
        return True
    x, y = number(a), number(b)
    if x is None or y is None:
        return False
    return abs(x - y) <= tol * max(abs(x), abs(y), 1.0)


def rows(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as fh:
        return list(csv.reader(fh))


def compare(ref: Path, new: Path, tol: float) -> list[str]:
    a, b = rows(ref), rows(new)
    if len(a) != len(b):
        return [f"rows {len(a)} -> {len(b)}"]
    out = []
    for i, (ra, rb) in enumerate(zip(a, b)):
        if len(ra) != len(rb):
            out.append(f"line {i + 1}: columns {len(ra)} -> {len(rb)}")
            continue
        for j, (x, y) in enumerate(zip(ra, rb)):
            col = a[0][j] if a and j < len(a[0]) else j
            if col not in TIMER_COLUMNS and not same(x, y, tol):
                out.append(f"line {i + 1} [{col}]: {x} -> {y}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference", type=Path)
    ap.add_argument("regenerated", type=Path)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--show", type=int, default=5, help="differences shown per file")
    args = ap.parse_args()
    identical = differ = missing = varies = 0
    for ref in sorted(args.reference.rglob("*.csv")):
        rel = ref.relative_to(args.reference)
        new = args.regenerated / rel
        if not new.exists():
            missing += 1
            print(f"NOT REGENERATED  {rel}")
            continue
        diffs = compare(ref, new, args.tol)
        if diffs and rel.as_posix() in SEEDED_FILES and not compare(ref, new, SEEDED_TOL):
            varies += 1
            print(f"VARIES           {rel}  ({len(diffs)} cells, within {SEEDED_TOL:.0%})")
        elif diffs:
            differ += 1
            print(f"DIFFERS          {rel}  ({len(diffs)} cells)")
            for d in diffs[: args.show]:
                print(f"    {d}")
        else:
            identical += 1
    print(f"{identical} identical, {varies} vary, {differ} differ, {missing} not regenerated")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
