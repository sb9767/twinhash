#!/usr/bin/env bash
# Builds the compiled microbenchmarks this experiment group's live launchers
# (../run/g4_contention_bench.sh and friends) need, into TEMP -- nothing is
# checked in pre-built. CPU sources (g++) build unconditionally; the CUDA
# source only builds if nvcc is on PATH (it touches the GPU when run, so
# run_offline.sh never invokes it).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/07_opt_hw/sec4_opt_lookup/native -> ... -> experiments -> repo root
ROOT="$(cd "$HERE/../../../.." && pwd)"
OUT="$ROOT/temp/opt_hw_native"
mkdir -p "$OUT"

echo "building CPU benches into $OUT"
g++ -O3 -std=c++17 -o "$OUT/g4_bench_cpu" "$HERE/g4_bench_cpu.cpp"
g++ -O3 -std=c++17 -o "$OUT/g4_native_bench" "$HERE/g4_native_bench.cpp"
g++ -O3 -std=c++17 -o "$OUT/g4_busy_spin" "$HERE/g4_busy_spin.cpp"

if command -v nvcc >/dev/null 2>&1; then
  echo "nvcc found, building GPU bench into $OUT"
  nvcc -O3 -o "$OUT/g4_gpu_bench" "$HERE/g4_gpu_bench.cu"
else
  echo "nvcc not on PATH -- skipping g4_gpu_bench.cu (GPU bench not built; see g4_gpu_bench_v1.cu for the earlier version)" >&2
fi

echo "done: $OUT"
