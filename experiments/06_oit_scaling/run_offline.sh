#!/bin/bash
# Offline regeneration for experiments/06_oit_scaling (Fig. 9 and Sec. VII multinode).
#
# Cross-group dependency: fig09_oit_entries/oit_working_set.py imports
# experiments/01_characterization/table1_benchmarks/build_x5_benchmark_table_v2.py (as `x5`)
# for its path constants and loader helpers, and also reads that script's own output CSV
# (results/processed/table1_benchmarks/bench_characterization_v2.csv) directly. That script
# lives in a different experiment group (it is also Table I's own
# source), so this file runs it first rather than silently assuming its output already
# exists -- it is read-only here, never edited.
#
# Usage:
#   bash experiments/06_oit_scaling/run_offline.sh
#   TWINHASH_PROCESSED=/path/to/scratch bash experiments/06_oit_scaling/run_offline.sh
# Compare against the frozen values with:
#   ${PYTHON:-python} experiments/common/compare_csv.py results/processed/fig09_oit_entries \
#       "${TWINHASH_PROCESSED:-results/processed}/fig09_oit_entries"
#   ${PYTHON:-python} experiments/common/compare_csv.py results/processed/sec7_multinode \
#       "${TWINHASH_PROCESSED:-results/processed}/sec7_multinode"
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Prerequisite (see header): produces results/processed/table1_benchmarks/bench_characterization_v2.csv,
# which oit_working_set.py reads. Harmless to re-run if it has already been run for Table I itself.
"${PYTHON:-python}" "$HERE/../01_characterization/table1_benchmarks/build_x5_benchmark_table_v2.py"

"${PYTHON:-python}" "$HERE/fig09_oit_entries/oit_working_set.py"
"${PYTHON:-python}" "$HERE/fig09_oit_entries/paper_fig_oit_r1.py"
"${PYTHON:-python}" "$HERE/sec7_multinode/x9_multinode_sim.py"
