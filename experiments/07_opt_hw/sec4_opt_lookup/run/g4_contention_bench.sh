#!/usr/bin/env bash
# Task (c), contention: repeat the user-space hashmap lookup and syscall
# benchmarks while N=nproc busy processes load all cores, to emulate
# concurrent tool workers on a shared host. Always kills the busy processes
# on exit (trap), even on error/interrupt -- this is a shared multi-tenant
# server, so the stress window is kept as short as possible.
set -uo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/07_opt_hw/sec4_opt_lookup/run -> ... -> experiments -> repo root
ROOT="$(cd "$DIR/../../../.." && pwd)"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
NATIVE_BUILD="$ROOT/temp/opt_hw_native"   # built by ../native/build.sh
BIN_CPU="$NATIVE_BUILD/g4_bench_cpu"
BIN_SPIN="$NATIVE_BUILD/g4_busy_spin"
OUT="${1:-$RAW/rev1/g4_hw_opt/raw/contention_bench.csv}"
N=$(nproc)

mkdir -p "$(dirname "$OUT")"
echo "mode,param,iters,mean_ns,p50_ns,p99_ns,condition" > "$OUT"

pids=()
cleanup() {
  if [ "${#pids[@]}" -gt 0 ]; then
    kill "${pids[@]}" 2>/dev/null || true
    wait 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[baseline] nproc=$N, running without contention..." >&2
"$BIN_CPU" hashmap 100000 500000  | sed 's/$/,baseline/'  >> "$OUT"
"$BIN_CPU" hashmap 1000000 500000 | sed 's/$/,baseline/'  >> "$OUT"
"$BIN_CPU" syscall 200000         | sed 's/$/,baseline/'  >> "$OUT"
"$BIN_CPU" eventfd 200000         | sed 's/$/,baseline/'  >> "$OUT"
"$BIN_CPU" ioctl 200000           | sed 's/$/,baseline/'  >> "$OUT"

echo "[contention] launching $N busy processes..." >&2
for i in $(seq 1 "$N"); do
  "$BIN_SPIN" &
  pids+=("$!")
done
sleep 1

echo "[contention] running benchmarks under $N-way load..." >&2
COND="contended_N${N}"
"$BIN_CPU" hashmap 100000 20000  | sed "s/\$/,${COND}/" >> "$OUT"
"$BIN_CPU" hashmap 1000000 20000 | sed "s/\$/,${COND}/" >> "$OUT"
"$BIN_CPU" syscall 20000         | sed "s/\$/,${COND}/" >> "$OUT"
"$BIN_CPU" eventfd 20000         | sed "s/\$/,${COND}/" >> "$OUT"
"$BIN_CPU" ioctl 20000           | sed "s/\$/,${COND}/" >> "$OUT"

echo "[contention] done, killing busy processes..." >&2
cleanup
trap - EXIT INT TERM
echo "done -> $OUT" >&2
