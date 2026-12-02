#!/usr/bin/env bash
# g4_numa_vmstat_sampler.sh
#
# Task (a) visibility audit: sample /proc/vmstat NUMA/page-migration counters
# and /proc/sys/kernel/numa_balancing every 10s for 10 minutes on this shared
# host, to report a background page-migration rate (pages/s, bytes/s).
#
# This host is SHARED (other users' jobs may run concurrently), so the
# counters below are total system-wide background activity, not activity we
# generated. That is the point: physical placement moves underneath any one
# process without that process doing anything.
#
# Usage: g4_numa_vmstat_sampler.sh <output_tsv> <duration_s> <interval_s>
set -euo pipefail

OUT="${1:?output tsv path required}"
DURATION_S="${2:-600}"
INTERVAL_S="${3:-10}"

mkdir -p "$(dirname "$OUT")"

{
  echo "# host=$(hostname) kernel=$(uname -r) start=$(date -Is)"
  echo "# numa_nodes_online=$(cat /sys/devices/system/node/online 2>/dev/null || echo unknown)"
  echo "# numa_balancing_at_start=$(cat /proc/sys/kernel/numa_balancing)"
  printf "epoch_s\tnuma_balancing\tpgmigrate_success\tpgmigrate_fail\tnuma_pages_migrated\tnuma_hint_faults\tnuma_hint_faults_local\tnuma_pte_updates\tthp_migration_success\tpgdemote_kswapd\tpgdemote_direct\tpgdemote_khugepaged\tpgpromote_success\tpgpromote_candidate\n"
} > "$OUT"

END=$(( $(date +%s) + DURATION_S ))
while [ "$(date +%s)" -lt "$END" ]; do
  epoch=$(date +%s)
  nb=$(cat /proc/sys/kernel/numa_balancing)
  vmstat=/proc/vmstat
  get() { grep -m1 -E "^$1 " "$vmstat" | awk '{print $2}'; }
  pgmig_ok=$(get pgmigrate_success); pgmig_ok=${pgmig_ok:-0}
  pgmig_fail=$(get pgmigrate_fail); pgmig_fail=${pgmig_fail:-0}
  numa_pages=$(get numa_pages_migrated); numa_pages=${numa_pages:-0}
  numa_hint=$(get numa_hint_faults); numa_hint=${numa_hint:-0}
  numa_hint_local=$(get numa_hint_faults_local); numa_hint_local=${numa_hint_local:-0}
  numa_pte=$(get numa_pte_updates); numa_pte=${numa_pte:-0}
  thp_mig=$(get thp_migration_success); thp_mig=${thp_mig:-0}
  pgdem_kswapd=$(get pgdemote_kswapd); pgdem_kswapd=${pgdem_kswapd:-0}
  pgdem_direct=$(get pgdemote_direct); pgdem_direct=${pgdem_direct:-0}
  pgdem_khuge=$(get pgdemote_khugepaged); pgdem_khuge=${pgdem_khuge:-0}
  pgprom_ok=$(get pgpromote_success); pgprom_ok=${pgprom_ok:-0}
  pgprom_cand=$(get pgpromote_candidate); pgprom_cand=${pgprom_cand:-0}
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$epoch" "$nb" "$pgmig_ok" "$pgmig_fail" "$numa_pages" "$numa_hint" \
    "$numa_hint_local" "$numa_pte" "$thp_mig" "$pgdem_kswapd" "$pgdem_direct" \
    "$pgdem_khuge" "$pgprom_ok" "$pgprom_cand" >> "$OUT"
  sleep "$INTERVAL_S"
done

echo "# end=$(date -Is)" >> "$OUT"
