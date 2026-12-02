#!/bin/bash
# Offline regeneration for experiments/04_placement (Fig. 14 only -- the RTL check under
# this same group directory belongs to a different part of the port and is not run here).
#
# Dependency order: e6.py writes e6_placement_gain.csv (the tau-bench tool-object panel);
# e6_ext.py reads that same file for its tau-bench panel and adds the response-object 3x3
# grid, writing e6_placement_two_axis.csv. Both honour TWINHASH_PROCESSED.
#
# Usage:
#   bash experiments/04_placement/run_offline.sh
#   TWINHASH_PROCESSED=/path/to/scratch bash experiments/04_placement/run_offline.sh
# Compare against the frozen values with:
#   ${PYTHON:-python} experiments/common/compare_csv.py results/processed/fig14_placement_gain \
#       "${TWINHASH_PROCESSED:-results/processed}/fig14_placement_gain"
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${PYTHON:-python}" "$HERE/fig14_placement_gain/e6.py"
"${PYTHON:-python}" "$HERE/fig14_placement_gain/e6_ext.py"
