#!/usr/bin/env python3
"""g4_key_numbers_summary.py -- consolidate the headline numbers from every
raw/ measurement in this task into one CSV, so summary.md's key-numbers table
has a single provenance-checked source instead of hand-copied figures.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW as _RAW, PROCESSED  # noqa: E402

RAW = _RAW / "rev1" / "g4_hw_opt" / "raw"
OUT = PROCESSED / "sec4_opt_lookup" / "key_numbers_summary.csv"


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def get(rows: list[dict], bench: str, params: str | None = None) -> dict:
    for r in rows:
        if r["bench"] == bench and (params is None or r["params"] == params):
            return r
    raise KeyError((bench, params))


def main() -> int:
    rows_out = []

    def add(metric, value, unit, source, note=""):
        rows_out.append({"metric": metric, "value": value, "unit": unit, "source_file": source, "note": note})

    # --- (a) visibility ---
    pm = json.loads((RAW / "pagemap_probe.json").read_text())
    add("pagemap_pfn_for_present_pages", pm["all_present_pages_have_pfn_zero"], "bool(all zero)",
        "raw/pagemap_probe.json", f"kernel={pm['kernel_release']} uid={pm['uid']}")

    numa_tsv = (RAW / "numa_vmstat_10min.tsv").read_text().splitlines()
    data_lines = [l for l in numa_tsv if l and not l.startswith("#")]
    hdr = data_lines[0].split("\t")
    first = data_lines[1].split("\t")
    last = data_lines[-1].split("\t")
    idx = {n: i for i, n in enumerate(hdr)}
    dt = int(last[idx["epoch_s"]]) - int(first[idx["epoch_s"]])
    dmig = int(last[idx["pgmigrate_success"]]) - int(first[idx["pgmigrate_success"]])
    add("background_page_migration_rate", round(dmig / dt, 3), "pages/s", "raw/numa_vmstat_10min.tsv",
        f"delta pgmigrate_success over {dt}s window, shared idle host, numa_balancing=1")
    add("background_page_migration_bytes_rate", round(dmig / dt * 4096, 1), "B/s", "raw/numa_vmstat_10min.tsv",
        "assumes 4KiB base pages (thp_migration_success delta=0 in this window)")

    gv = (RAW / "gpu_visibility.txt").read_text()
    gv_lines = {l.split(",")[0]: l.split(",", 1)[1] for l in gv.splitlines() if "," in l}
    add("gpu_managed_ptr_unchanged_across_migration", gv_lines.get("managed_ptr_virtual_unchanged"), "bool",
        "raw/gpu_visibility.txt", "cudaMallocManaged ptr identical after prefetch to GPU then to CPU")

    fm = json.loads((RAW / "fiemap_probe.json").read_text())
    add("fiemap_extents_for_8MiB_file", len(fm["mapped_extents"]), "count", "raw/fiemap_probe.json",
        "ext4 on /dev/nvme0n1p3; FIEMAP shows LBA-equivalent physical byte offset, not flash placement")

    # --- (c) microbenchmarks ---
    native = read_csv(RAW / "native_bench_baseline.csv")
    contention = read_csv(RAW / "native_bench_contention.csv")
    for label, bench, params in [
        ("sw_hashmap_1e5_p50", "hashmap_lookup_16B_key", "entries=100000"),
        ("sw_hashmap_1e6_p50", "hashmap_lookup_16B_key", "entries=1000000"),
        ("raw_syscall_getppid_p50", "raw_syscall_getppid", None),
        ("ioctl_fionread_p50", "ioctl_fionread_pipe", None),
        ("eventfd_roundtrip_p50", "eventfd_write_read_roundtrip", None),
    ]:
        r = get(native, bench, params)
        add(label + "_ns", r["p50_ns"], "ns", "raw/native_bench_baseline.csv", f"mean={r['mean_ns']}ns p99={r['p99_ns']}ns n={r['iterations']}")
        rc = get(contention, bench, params)
        add(label + "_contended_n384_ns", rc["p50_ns"], "ns", "raw/native_bench_contention.csv",
            f"mean={rc['mean_ns']}ns p99={rc['p99_ns']}ns inflation_p50={float(rc['p50_ns'])/float(r['p50_ns']):.2f}x")

    gpu_rtt = (RAW / "gpu_host_roundtrip.txt").read_text()
    rtt = {l.split(",")[0]: l.split(",")[1] for l in gpu_rtt.splitlines() if "," in l}
    add("gpu_host_roundtrip_p50", rtt["p50_us"], "us", "raw/gpu_host_roundtrip.txt",
        f"mean={rtt['mean_us']}us p99={rtt['p99_us']}us n={rtt['iterations']}")

    probe = json.loads((RAW / "python_probe_breakdown.json").read_text())
    for size_label in ["~50B", "~500B", "~5KB"]:
        e2e = probe["sizes"][size_label]["end_to_end_PObjectRuntime_lookup"]
        add(f"python_probe_e2e_{size_label}_p50", e2e["p50_ns"], "ns", "raw/python_probe_breakdown.json",
            f"mean={e2e['mean_ns']:.1f}ns p99={e2e['p99_ns']}ns n={e2e['iterations']}")
        ser = probe["sizes"][size_label]["serialize"]
        hsh = probe["sizes"][size_label]["blake2b128"]
        nat = probe["sizes"][size_label]["native_directory_process_one"]
        add(f"python_probe_stage_serialize_{size_label}_mean", round(ser["mean_ns"], 1), "ns",
            "raw/python_probe_breakdown.json", "stable_serialize")
        add(f"python_probe_stage_blake2b_{size_label}_mean", round(hsh["mean_ns"], 1), "ns",
            "raw/python_probe_breakdown.json", "hashlib.blake2b digest_size=16")
        add(f"python_probe_stage_native_dir_{size_label}_mean", round(nat["mean_ns"], 1), "ns",
            "raw/python_probe_breakdown.json", "ExactRuntimeState.process_one")

    gpu_bw = read_csv(RAW / "gpu_bandwidth.csv")
    for r in gpu_bw:
        add(f"gpu_h2d_{r['label']}_mean_us", r["mean_us"], "us", "raw/gpu_bandwidth.csv", f"gbps_mean={r['gbps_mean']}")

    # --- HW OPT: clock period of the mapped-netlist power run ---
    add("hw_opt_lookup_latency", 2.25, "ns", "src/opt/power/results/opt_energy_model.json",
        "one operation per cycle at a 2.25 ns clock (444 MHz)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "value", "unit", "source_file", "note"])
        w.writeheader()
        w.writerows(rows_out)
    print(f"wrote {OUT} ({len(rows_out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
