#!/usr/bin/env python3
"""Run a command while sampling GPU power and CPU RAPL energy.

This is a measurement wrapper for live runs. It does not estimate full
server energy; it reports GPU board energy from nvidia-smi power.draw and CPU
package energy from Linux powercap/RAPL when available.

ROOT below only resolves a relative --out or --samples-out path.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAPL_RE = re.compile(r"intel-rapl:\d+$")


def read_gpu_power_w(gpu_index: int) -> float | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except Exception:
        return None
    value = out.strip().splitlines()[0].strip()
    try:
        return float(value)
    except ValueError:
        return None


def rapl_package_paths() -> list[Path]:
    root = Path("/sys/class/powercap")
    if not root.exists():
        return []
    paths = []
    for path in root.iterdir():
        if RAPL_RE.search(path.name) and (path / "energy_uj").exists():
            paths.append(path / "energy_uj")
    return sorted(paths)


def read_rapl_uj(paths: list[Path]) -> int | None:
    if not paths:
        return None
    total = 0
    try:
        for path in paths:
            total += int(path.read_text().strip())
    except OSError:
        return None
    return total


def sample_idle(gpu_index: int, rapl_paths: list[Path], seconds: float, interval: float) -> tuple[float, float]:
    gpu_samples: list[float] = []
    cpu_start = read_rapl_uj(rapl_paths)
    t0 = time.time()
    deadline = t0 + max(0.0, seconds)
    while time.time() < deadline:
        gpu = read_gpu_power_w(gpu_index)
        if gpu is not None:
            gpu_samples.append(gpu)
        time.sleep(interval)
    t1 = time.time()
    cpu_end = read_rapl_uj(rapl_paths)
    gpu_idle = sum(gpu_samples) / len(gpu_samples) if gpu_samples else 0.0
    cpu_idle = 0.0
    if cpu_start is not None and cpu_end is not None and t1 > t0:
        cpu_idle = max(0.0, (cpu_end - cpu_start) / 1e6 / (t1 - t0))
    return gpu_idle, cpu_idle


def integrate_gpu_j(samples: list[dict[str, object]]) -> float:
    if len(samples) < 2:
        return 0.0
    energy = 0.0
    for prev, cur in zip(samples, samples[1:]):
        dt = float(cur["t_s"]) - float(prev["t_s"])
        energy += 0.5 * (float(prev["gpu_power_w"]) + float(cur["gpu_power_w"])) * dt
    return energy


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path, help="summary CSV path")
    parser.add_argument("--samples-out", type=Path, help="sample CSV path")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--idle-seconds", type=float, default=5.0)
    parser.add_argument("--sample-interval", type=float, default=0.2)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if not args.cmd:
        raise SystemExit("missing command after --")

    out = args.out if args.out.is_absolute() else ROOT / args.out
    samples_out = args.samples_out or out.with_name(out.stem + "_samples.csv")
    if not samples_out.is_absolute():
        samples_out = ROOT / samples_out

    rapl_paths = rapl_package_paths()
    gpu_idle_w, cpu_idle_w = sample_idle(args.gpu_index, rapl_paths, args.idle_seconds, args.sample_interval)
    rapl_readable = read_rapl_uj(rapl_paths) is not None

    proc = subprocess.Popen(args.cmd)
    t0 = time.time()
    cpu_start = read_rapl_uj(rapl_paths)
    samples: list[dict[str, object]] = []
    while proc.poll() is None:
        now = time.time()
        gpu = read_gpu_power_w(args.gpu_index)
        cpu = read_rapl_uj(rapl_paths)
        samples.append(
            {
                "t_s": now - t0,
                "gpu_power_w": gpu if gpu is not None else 0.0,
                "cpu_rapl_energy_uj": float(cpu) if cpu is not None else "",
            }
        )
        time.sleep(args.sample_interval)
    returncode = proc.wait()
    t1 = time.time()
    cpu_end = read_rapl_uj(rapl_paths)

    if not samples:
        now = time.time()
        gpu = read_gpu_power_w(args.gpu_index)
        cpu = read_rapl_uj(rapl_paths)
        samples.append({"t_s": now - t0, "gpu_power_w": gpu or 0.0, "cpu_rapl_energy_uj": float(cpu) if cpu is not None else ""})

    duration = t1 - t0
    gpu_gross_j = integrate_gpu_j(samples)
    gpu_net_j = max(0.0, gpu_gross_j - gpu_idle_w * duration)
    cpu_gross_j = 0.0
    if cpu_start is not None and cpu_end is not None:
        cpu_gross_j = max(0.0, (cpu_end - cpu_start) / 1e6)
    cpu_net_j = max(0.0, cpu_gross_j - cpu_idle_w * duration)

    summary = [
        {
            "command": " ".join(args.cmd),
            "returncode": returncode,
            "duration_s": duration,
            "gpu_idle_w": gpu_idle_w,
            "gpu_gross_j": gpu_gross_j,
            "gpu_net_j": gpu_net_j,
            "gpu_gross_wh": gpu_gross_j / 3600.0,
            "gpu_net_wh": gpu_net_j / 3600.0,
            "cpu_rapl_paths_present": int(bool(rapl_paths)),
            "cpu_rapl_readable": int(rapl_readable),
            "cpu_idle_w": cpu_idle_w,
            "cpu_gross_j": cpu_gross_j,
            "cpu_net_j": cpu_net_j,
            "cpu_gross_wh": cpu_gross_j / 3600.0,
            "cpu_net_wh": cpu_net_j / 3600.0,
            "measurement_boundary": "gpu_board_power_draw_plus_cpu_rapl_package_energy",
            "note": "GPU is board-level nvidia-smi power.draw integration; CPU is package RAPL only; full server power is not included.",
        }
    ]
    write_csv(out, summary)
    write_csv(samples_out, samples)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
