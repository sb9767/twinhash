#!/usr/bin/env python3
"""Task (a): compute page-migration rate (pages/s, bytes/s) from the 10-minute
/proc/vmstat sample collected by g4_numa_vmstat_sample.sh. Cumulative
(since-boot) counters -> rate = (last-first)/(t_last-t_first). Assumes each
pgmigrate_success unit is one 4 KiB base page (mm/migrate.c increments this
counter by the page count being migrated, so a THP migration adds
HPAGE_PMD_NR (512) rather than 1 -- treated here as an assumption, not a
line we've read in mm/migrate.c on this exact kernel, and flagged as such).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW  # noqa: E402

PAGE_BYTES = 4096


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else
                RAW / "rev1" / "g4_hw_opt" / "raw" / "numa_vmstat_sample.tsv")
    with path.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
    if len(rows) < 2:
        print("not enough samples")
        return 1

    first, last = rows[0], rows[-1]
    dt = float(last["epoch_s"]) - float(first["epoch_s"])
    print(f"file: {path}")
    print(f"samples: {len(rows)}  span: {dt:.1f}s ({first['iso_time']} -> {last['iso_time']})")
    print(f"numa_balancing: {first['numa_balancing']} (constant: {len(set(r['numa_balancing'] for r in rows))==1})")

    keys = [k for k in first if k not in ("epoch_s", "iso_time", "numa_balancing")]
    print(f"\n{'counter':28s} {'first':>14s} {'last':>14s} {'delta':>12s} {'per_s':>12s}")
    migrate_rate_pages_s = None
    for k in keys:
        v0, v1 = int(first[k]), int(last[k])
        delta = v1 - v0
        rate = delta / dt if dt > 0 else 0.0
        print(f"{k:28s} {v0:14d} {v1:14d} {delta:12d} {rate:12.3f}")
        if k == "pgmigrate_success":
            migrate_rate_pages_s = rate

    if migrate_rate_pages_s is not None:
        bytes_s = migrate_rate_pages_s * PAGE_BYTES
        print(f"\npgmigrate_success rate: {migrate_rate_pages_s:.3f} pages/s"
              f" (assuming 4KiB pages) = {bytes_s:,.0f} B/s = {bytes_s/1e6:.3f} MB/s")
        print("NOTE: host is shared/multi-tenant (15-16 concurrent users during this "
              "sample; see raw/numa_vmstat_sample.log and uptime in summary.md) -- this "
              "rate is background system activity, not an isolated/controlled experiment, "
              "and not attributable to this task's own processes alone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
