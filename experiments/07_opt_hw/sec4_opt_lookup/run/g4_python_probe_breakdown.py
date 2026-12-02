#!/usr/bin/env python3
"""Break down the software OIT probe (24-32 us per call in the paper) into its three stages, at
realistic tool-argument sizes (~50B, ~500B, ~5KB canonical JSON):

  1. canonical serialization  -- oit.trace_utils.stable_serialize
  2. BLAKE2b-128              -- hashlib.blake2b(..., digest_size=16)
  3. native directory call    -- ExactRuntimeState.process_one via the same
                                  built extension oit.native.load_extension
                                  uses (src/oit/native_src/*)

Also re-measures the full, real OITRuntime.lookup() end-to-end at the
same three sizes for direct comparison against the paper's 24-32us figure
(reproducing the same measurement tools/benchmark_pobject_lookup.py makes,
just swept over payload size instead of a single fixed payload).

No GPU use. CPU-only.
"""
from __future__ import annotations

import csv
import hashlib
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # experiments/
from common.paths import PROCESSED  # noqa: E402
from oit.trace_utils import stable_serialize  # noqa: E402
from oit.runtime import OITRuntime, signed_u64  # noqa: E402
from oit.native import load_extension  # noqa: E402

OUT_CSV = PROCESSED / "sec4_opt_lookup" / "python_probe_breakdown.csv"

TARGET_SIZES = [50, 500, 5000]
N_ITERS = 5000
N_WARMUP = 200


def percentile(values: list[float], frac: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(frac * (len(ordered) - 1))))
    return ordered[idx]


def stats_row(name: str, target_bytes: int, actual_bytes: int, samples_ns: list[float]) -> dict[str, Any]:
    return {
        "stage": name,
        "target_bytes": target_bytes,
        "actual_key_bytes": actual_bytes,
        "n": len(samples_ns),
        "mean_ns": statistics.fmean(samples_ns),
        "p50_ns": percentile(samples_ns, 0.50),
        "p99_ns": percentile(samples_ns, 0.99),
    }


def build_wrapper(term_len: int, idx: int) -> dict[str, Any]:
    tag = f"{idx:08d}"
    pad_len = max(0, term_len - len(tag))
    input_obj = {"term": tag + ("x" * pad_len), "top_k_results": 1}
    return {"task": "hotpotqa", "tool": "docstore_search", "input": input_obj, "state_epoch": "immutable"}


def find_term_len(target_bytes: int) -> tuple[int, int]:
    """Grow term_len until the canonical serialization is as close to
    target_bytes as possible without exceeding it much."""
    term_len = 0
    actual = len(stable_serialize(build_wrapper(0, 0)).encode("utf-8"))
    while actual < target_bytes:
        term_len += 1
        actual = len(stable_serialize(build_wrapper(term_len, 0)).encode("utf-8"))
    return term_len, actual


def bench_stage_breakdown(ext) -> list[dict[str, Any]]:
    directory = ext.ExactRuntimeState(1 << 20)
    rows: list[dict[str, Any]] = []
    for target in TARGET_SIZES:
        term_len, actual_bytes = find_term_len(target)
        serialize_ns: list[float] = []
        hash_ns: list[float] = []
        unpack_ns: list[float] = []
        native_ns: list[float] = []
        total_ns: list[float] = []

        for i in range(-N_WARMUP, N_ITERS):
            wrapper = build_wrapper(term_len, i if i >= 0 else i + 10_000_000)
            t0 = time.perf_counter_ns()
            text = stable_serialize(wrapper)
            t1 = time.perf_counter_ns()
            digest_bytes = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).digest()
            t2 = time.perf_counter_ns()
            lo = signed_u64(int.from_bytes(digest_bytes[:8], "little"))
            hi = signed_u64(int.from_bytes(digest_bytes[8:], "little"))
            t3 = time.perf_counter_ns()
            _hit, _slot, _n = directory.process_one(lo, hi, i, False, False)
            t4 = time.perf_counter_ns()
            if i >= 0:
                serialize_ns.append(t1 - t0)
                hash_ns.append(t2 - t1)
                unpack_ns.append(t3 - t2)
                native_ns.append(t4 - t3)
                total_ns.append(t4 - t0)

        rows.append(stats_row("1_canonical_serialize", target, actual_bytes, serialize_ns))
        rows.append(stats_row("2_blake2b128", target, actual_bytes, hash_ns))
        rows.append(stats_row("3_key_unpack_lo_hi", target, actual_bytes, unpack_ns))
        rows.append(stats_row("4_native_directory_process_one", target, actual_bytes, native_ns))
        rows.append(stats_row("5_sum_of_stages(measured_total)", target, actual_bytes, total_ns))
    return rows


def bench_full_lookup() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    runtime = OITRuntime("memoize", capacity=1 << 20)
    for target in TARGET_SIZES:
        term_len, actual_bytes_probe = find_term_len(target)
        # warmup
        for i in range(200):
            wrapper = build_wrapper(term_len, -(i + 1))
            lookup = runtime.lookup("hotpotqa", "docstore_search", wrapper["input"])
            runtime.commit(lookup, {"result": i})
        samples: list[float] = []
        for i in range(N_ITERS):
            wrapper = build_wrapper(term_len, i + 1_000_000)
            start = time.perf_counter_ns()
            lookup = runtime.lookup("hotpotqa", "docstore_search", wrapper["input"])
            samples.append(float(time.perf_counter_ns() - start))
            runtime.commit(lookup, {"result": i})
        rows.append(stats_row("full_PObjectRuntime.lookup(unique_miss)", target, actual_bytes_probe, samples))  # output label kept stable (serialized name)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ext = load_extension(verbose=False)
    rows = bench_stage_breakdown(ext)
    rows.extend(bench_full_lookup())
    write_csv(OUT_CSV, rows)
    print(f"iterations={N_ITERS} warmup={N_WARMUP}")
    for row in rows:
        print(
            f"{row['stage']:38s} target={row['target_bytes']:5d}B actual={row['actual_key_bytes']:5d}B "
            f"n={row['n']:5d}  mean={row['mean_ns']/1000:8.3f}us  p50={row['p50_ns']/1000:8.3f}us  "
            f"p99={row['p99_ns']/1000:8.3f}us"
        )
    print(f"wrote {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
