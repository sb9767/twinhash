#!/usr/bin/env python3
"""x7 step 3: cycle-by-cycle comparator between the RTL's dumped response
stream (x7_tb_driver.sv, one line per accepted op, in issue order) and the
Python golden model (x7_opt_golden_model.py), replayed fresh from the same
.ops file -- the golden model is always recomputed here rather than trusting
any precomputed "expected" CSV, so there is exactly one source of truth for
"expected" throughout this tool (self-test, stress-generator asserts, and
this comparator all call the same OptPlacementTableModel.step()).

Exit status is nonzero iff there is at least one field mismatch or the
response counts differ, so this doubles as a pass/fail gate for the
orchestration script.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import ROOT  # noqa: E402,F401  (imported for side effect: puts src/ on sys.path)
from opt.model.x7_opt_golden_model import RSP_FIELDS, run_golden_on_file  # noqa: E402

# Field widths/kinds match x7_tb_driver.sv's $fdisplay format string exactly:
# "%01x %01b %01b %01x %01x %016x %010x %04x %02x %01b %01b %032x %01x %016x %010x"
_BOOL_FIELDS = {"hit", "err", "alloc_fail", "victim_valid"}


def parse_rtl_rsp_line(line: str) -> tuple:
    toks = line.split()
    if len(toks) != len(RSP_FIELDS):
        raise ValueError(f"expected {len(RSP_FIELDS)} fields, got {len(toks)}: {line!r}")
    out = []
    for field, tok in zip(RSP_FIELDS, toks):
        if field in _BOOL_FIELDS:
            out.append(bool(int(tok, 2)))
        else:
            out.append(int(tok, 16))
    return tuple(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", required=True, type=Path)
    ap.add_argument("--rtl-rsp", required=True, type=Path)
    ap.add_argument("--mismatches-csv", required=True, type=Path)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    expected = run_golden_on_file(args.ops)
    with open(args.rtl_rsp, "r", encoding="ascii") as fh:
        rtl_lines = [ln for ln in (line.strip() for line in fh) if ln]
    rtl = [parse_rtl_rsp_line(ln) for ln in rtl_lines]

    n_expected, n_rtl = len(expected), len(rtl)
    n = min(n_expected, n_rtl)

    mismatches = []
    for i in range(n):
        e = expected[i].as_tuple()
        r = rtl[i]
        if e != r:
            diff_fields = [f for f, ev, rv in zip(RSP_FIELDS, e, r) if ev != rv]
            mismatches.append((i, diff_fields, e, r))

    args.mismatches_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.mismatches_csv, "w", newline="", encoding="ascii") as fh:
        w = csv.writer(fh)
        w.writerow(["op_index", "diff_fields"] + [f"expected_{f}" for f in RSP_FIELDS]
                   + [f"rtl_{f}" for f in RSP_FIELDS])
        for i, diff_fields, e, r in mismatches:
            w.writerow([i, "|".join(diff_fields)] + list(e) + list(r))

    # "Set-conflict" evidence: victim_valid=1 means an INSERT/FILL_START hit a
    # full-but-evictable set and PLRU had to pick a victim; alloc_fail=1 means
    # a full set had nothing evictable at all (every way FILLING or ref>0).
    # Reported from the RTL's own dump (not golden) so it's a direct hardware
    # observation, not just a model prediction.
    victim_count = sum(1 for r in rtl if r[RSP_FIELDS.index("victim_valid")])
    alloc_fail_count = sum(1 for r in rtl if r[RSP_FIELDS.index("alloc_fail")])

    ok = (n_expected == n_rtl) and not mismatches
    print(f"[{args.label}] ops={n_expected} rtl_responses={n_rtl} "
          f"compared={n} mismatches={len(mismatches)} "
          f"set_conflict_victims={victim_count} alloc_fail={alloc_fail_count} "
          f"{'PASS' if ok else 'FAIL'}")
    if n_expected != n_rtl:
        print(f"[{args.label}] WARNING: response count mismatch "
              f"(golden={n_expected}, rtl={n_rtl})")
    for i, diff_fields, e, r in mismatches[:5]:
        print(f"[{args.label}]   mismatch at op #{i}: fields {diff_fields} "
              f"expected={e} rtl={r}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
