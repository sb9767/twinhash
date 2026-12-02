#!/bin/bash
# Recomputes this group's results from recorded data, in dependency order. Honours
# TWINHASH_PROCESSED. Starts no server, loads no model, and uses no GPU. Live launchers are
# in run/ and runtime_checks/.
#
# The per-panel values of Figs. 10 and 12 (fig10a-b, fig12a-f) are not computed here. They
# were reconciled by hand against the tables this script does produce, and their status and
# note columns say how each cell relates to those tables.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
FAIL=0
run_step() {
  echo "[02_reuse_e2e] $1"
  shift
  if ! "$PY" "$@"; then
    echo "[02_reuse_e2e] STEP FAILED: $*" >&2
    FAIL=$((FAIL + 1))
  fi
}

run_step "fig13_answer_quality: build_quality_summary_aligned.py" "$HERE/fig13_answer_quality/build_quality_summary_aligned.py"
run_step "fig12_reduction: build_replay_tables.py" "$HERE/fig12_reduction/build_replay_tables.py"
run_step "fig10_reuse_rate: build_reuse_rate_table.py (imports build_replay_tables.py; needs fig06_tool_determinism from 01_characterization)" "$HERE/fig10_reuse_rate/build_reuse_rate_table.py"
run_step "fig12_reduction: build_layer_saving_tables.py" "$HERE/fig12_reduction/build_layer_saving_tables.py"
run_step "sec6_scope: g3g5_amdahl.py" "$HERE/scope/g3g5_amdahl.py"
run_step "sec6_scope: g3g5_overhead.py" "$HERE/scope/g3g5_overhead.py"
run_step "sec6_scope: g3g5_cross_task.py (needs fig05_duplicates/m2_duplicate_content.csv from 01_characterization)" "$HERE/scope/g3g5_cross_task.py"
run_step "06_oit_scaling/fig09_oit_entries: g3g5_identity_growth.py" "$HERE/scope/g3g5_identity_growth.py"

echo "[02_reuse_e2e] done, fail_count=$FAIL"
exit "$FAIL"
