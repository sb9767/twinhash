#!/usr/bin/env bash
# Task (a): sample NUMA-balancing related /proc/vmstat counters every INTERVAL
# seconds for ITERS iterations (default 60 x 10s = 10 minutes). Cumulative
# kernel counters (since boot) are dumped raw; rate computation is done
# afterwards by g4_analyze_numa_vmstat.py. This host is shared (multi-tenant
# server), so the sampled rate is background system activity, not an
# isolated/controlled experiment.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/07_opt_hw/sec4_opt_lookup/run -> ... -> experiments -> repo root
ROOT="$(cd "$HERE/../../../.." && pwd)"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
OUT="${1:-$RAW/rev1/g4_hw_opt/raw/numa_vmstat_sample.tsv}"
ITERS="${2:-60}"
INTERVAL="${3:-10}"
KEYS="pgmigrate_success pgmigrate_fail numa_pages_migrated numa_hint_faults numa_hint_faults_local numa_pte_updates thp_migration_success pgdemote_kswapd pgdemote_direct pgdemote_khugepaged pgpromote_success pgpromote_candidate"

mkdir -p "$(dirname "$OUT")"
{
  printf "epoch_s\tiso_time\tnuma_balancing"
  for k in $KEYS; do printf "\t%s" "$k"; done
  printf "\n"
} > "$OUT"

for i in $(seq 1 "$ITERS"); do
  epoch=$(date +%s.%N)
  iso=$(date -Is)
  nb=$(cat /proc/sys/kernel/numa_balancing)
  line="${epoch}\t${iso}\t${nb}"
  for k in $KEYS; do
    v=$(grep -m1 "^${k} " /proc/vmstat | awk '{print $2}')
    v=${v:-0}
    line="${line}\t${v}"
  done
  printf "%b\n" "$line" >> "$OUT"
  if [ "$i" -lt "$ITERS" ]; then
    sleep "$INTERVAL"
  fi
done
touch "${OUT}.done"
echo "sampling complete: $ITERS samples over $((ITERS*INTERVAL))s -> $OUT"
