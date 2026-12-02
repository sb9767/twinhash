#!/usr/bin/env bash
# Regenerates every offline result into temp/regen/all, leaving results/processed untouched.
#
#   PYTHON=.venv/bin/python bash experiments/run_all.sh [group ...]
#
# Compare afterwards with:
#   .venv/bin/python experiments/common/compare_csv.py results/processed temp/regen/all
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
export PYTHON="${PYTHON:-python}"
export TWINHASH_PROCESSED="${TWINHASH_PROCESSED:-$ROOT/temp/regen/all}"
mkdir -p "$TWINHASH_PROCESSED"

GROUPS_TO_RUN=("$@")
if [ ${#GROUPS_TO_RUN[@]} -eq 0 ]; then
  GROUPS_TO_RUN=(01_characterization 02_reuse_e2e 03_kv_fetch 04_placement 05_validity_drift 06_oit_scaling 07_opt_hw)
fi

status=0
for group in "${GROUPS_TO_RUN[@]}"; do
  log="$TWINHASH_PROCESSED/$group.log"
  start=$SECONDS
  if bash "$HERE/$group/run_offline.sh" > "$log" 2>&1; then
    echo "ok    $group ($((SECONDS - start)) s)"
  else
    echo "FAIL  $group ($((SECONDS - start)) s), see $log"
    status=1
  fi
done
exit $status
