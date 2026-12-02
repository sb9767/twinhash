#!/usr/bin/env bash
# Offline analysis for 07_opt_hw: the lookup comparison (Sec. IV-C, IV-E) and OPT
# power on recorded agent traces. Every script reads recorded data only.
#
# Not run here: the live probes under sec4_opt_lookup/run/ and the gate-level check
# in sec4_opt_power/trace_check.py, which needs a simulator and a power analysis tool.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"

echo "[sec4_opt_lookup] key numbers summary"
"$PYTHON" "$HERE/sec4_opt_lookup/g4_key_numbers_summary.py"

echo "[sec4_opt_lookup] numa page-migration rate"
"$PYTHON" "$HERE/sec4_opt_lookup/g4_analyze_numa_vmstat.py"

echo "[sec4_opt_power] OPT power on recorded LATS traces"
"$PYTHON" "$HERE/sec4_opt_power/trace_power.py"

echo "07_opt_hw offline analysis done."
