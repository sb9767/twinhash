#!/usr/bin/env python3
"""g4_python_probe_breakdown_v1.py

NOTE (provenance): this is the exact script version that produced the
frozen raw/python_probe_breakdown.json in this experiment group.
g4_python_probe_breakdown.py is a later, independent, methodologically
similar implementation of the same measurement; both are kept (see
results/processed/sec4_opt_lookup/key_numbers_summary.csv, which cites
this one's output).

Task (c): break down the ~24-32us software P-Object probe into:
  1. canonical serialization  -- oit.trace_utils.stable_serialize
  2. BLAKE2b-128 hashing      -- hashlib.blake2b(..., digest_size=16)
  3. native directory call    -- ExactRuntimeState.process_one via the same
                                  built extension oit.native.load_extension
                                  uses (src/oit/native_src/*)
at ~50B / ~500B / ~5KB realistic tool-argument sizes, cross-checked against
a real end-to-end OITRuntime.lookup() call.
"""
from __future__ import annotations

import json
import hashlib
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # experiments/
from common.paths import RAW  # noqa: E402
from oit.trace_utils import stable_serialize  # noqa: E402  (same helper oit.runtime uses)
from oit.native import load_extension  # noqa: E402
from oit.runtime import OITRuntime, signed_u64  # noqa: E402


def cpu_model() -> str:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(p * (len(ordered) - 1))))
    return ordered[idx]


def summarize(samples_ns: list[float]) -> dict[str, float]:
    return {
        "iterations": len(samples_ns),
        "mean_ns": statistics.fmean(samples_ns),
        "p50_ns": percentile(samples_ns, 0.50),
        "p99_ns": percentile(samples_ns, 0.99),
        "min_ns": min(samples_ns),
        "max_ns": max(samples_ns),
    }


def make_payload(target_bytes: int, unique: int) -> dict[str, Any]:
    overhead_guess = 60
    pad_len = max(1, target_bytes - overhead_guess)
    query = ("q" * pad_len) + f"-u{unique}"
    return {"term": query, "top_k_results": 3, "unique": unique}


def bench_serialize(payloads: list[dict], batch: int = 200) -> tuple[list[float], list[str]]:
    samples = []
    texts = []
    n_batches = max(1, len(payloads) // batch)
    for b in range(n_batches):
        chunk = payloads[b * batch:(b + 1) * batch]
        if not chunk:
            break
        t0 = time.perf_counter_ns()
        local_texts = []
        for p in chunk:
            key = {"task": "hotpotqa", "tool": "docstore_search", "input": p, "state_epoch": "immutable"}
            local_texts.append(stable_serialize(key))
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / len(chunk))
        texts.extend(local_texts)
    return samples, texts


def bench_hash(texts: list[str], batch: int = 200) -> list[float]:
    samples = []
    n_batches = max(1, len(texts) // batch)
    for b in range(n_batches):
        chunk = texts[b * batch:(b + 1) * batch]
        if not chunk:
            break
        encoded = [t.encode("utf-8", errors="replace") for t in chunk]
        t0 = time.perf_counter_ns()
        for raw in encoded:
            hashlib.blake2b(raw, digest_size=16).digest()
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / len(chunk))
    return samples


def bench_native_directory(ext, texts: list[str], batch: int = 200) -> list[float]:
    directory = ext.ExactRuntimeState(1 << 20)
    samples = []
    seq = 0
    n_batches = max(1, len(texts) // batch)
    for b in range(n_batches):
        chunk = texts[b * batch:(b + 1) * batch]
        if not chunk:
            break
        digests = []
        for t in chunk:
            d = hashlib.blake2b(t.encode("utf-8", errors="replace"), digest_size=16).digest()
            digests.append((signed_u64(int.from_bytes(d[:8], "little")),
                             signed_u64(int.from_bytes(d[8:], "little"))))
        t0 = time.perf_counter_ns()
        for lo, hi in digests:
            seq += 1
            directory.process_one(lo, hi, seq, False, False)
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / len(chunk))
    return samples


def bench_end_to_end(target_bytes: int, count: int) -> list[float]:
    runtime = OITRuntime("memoize", capacity=1 << 20)
    for i in range(50):
        lookup = runtime.lookup("hotpotqa", "docstore_search", make_payload(target_bytes, -i - 1))
        runtime.commit(lookup, {"ok": True})
    samples = []
    for i in range(count):
        payload = make_payload(target_bytes, i)
        start = time.perf_counter_ns()
        lookup = runtime.lookup("hotpotqa", "docstore_search", payload)
        samples.append(float(time.perf_counter_ns() - start))
        runtime.commit(lookup, {"ok": True})
    return samples


def main() -> int:
    ext = load_extension(verbose=False)
    sizes = [("~50B", 50), ("~500B", 500), ("~5KB", 5000)]
    n_items = 20000

    results: dict[str, Any] = {"cpu_model": cpu_model(), "python_version": sys.version, "sizes": {}}

    for label, target_bytes in sizes:
        payloads = [make_payload(target_bytes, i) for i in range(n_items)]
        actual_bytes = len(json.dumps(payloads[0]).encode("utf-8"))

        ser_samples, texts = bench_serialize(payloads)
        hash_samples = bench_hash(texts)
        native_samples = bench_native_directory(ext, texts)
        e2e_samples = bench_end_to_end(target_bytes, 3000)

        results["sizes"][label] = {
            "target_bytes": target_bytes,
            "actual_input_json_bytes": actual_bytes,
            "wrapped_key_text_bytes_example": len(texts[0].encode("utf-8")),
            "serialize": summarize(ser_samples),
            "blake2b128": summarize(hash_samples),
            "native_directory_process_one": summarize(native_samples),
            "sum_of_three_components_mean_ns": (
                statistics.fmean(ser_samples) + statistics.fmean(hash_samples) + statistics.fmean(native_samples)
            ),
            "end_to_end_PObjectRuntime_lookup": summarize(e2e_samples),
        }

    out_dir = RAW / "rev1" / "g4_hw_opt" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "python_probe_breakdown.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
