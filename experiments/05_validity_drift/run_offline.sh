#!/usr/bin/env bash
# Offline regeneration for experiments/05_validity_drift, in dependency order. Honours
# TWINHASH_PROCESSED (point it at a scratch directory for a verification run; compare with
# experiments/common/compare_csv.py). No GPU, no model, no network.
#
# Not run here:
#   sec6e_validity/swe_files/run/*                  live Docker replays; st_swe_analyze.py reads their records
#   sec6e_validity/web_wikipedia/st_web_requery.py  live Wikipedia; its output is recorded in RAW/rev1/st_web
#   sec6e_validity/web_wikipedia/st_web_check_cost.py, st_web_flip_check.py   live Wikipedia, same
# st_web_diagnose.py and st_web_revisions.py run with --offline, from the recorded responses.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-python}"
WORKERS="${WORKERS:-32}"
PROC="${TWINHASH_PROCESSED:-$ROOT/results/processed}"

# oit_working_set.py (audit_impact, hidden_input) reads Table I's CSVs from PROCESSED. They belong to
# 01_characterization, so a scratch run starts from their frozen copy.
if [ ! -e "$PROC/table1_benchmarks/bench_characterization_v2.csv" ]; then
  mkdir -p "$PROC/table1_benchmarks"
  cp "$ROOT/results/processed/table1_benchmarks/"*.csv "$PROC/table1_benchmarks/"
fi

echo "=== sec6e_guard_ablation (evidence first, table last) ==="
for s in x2_row1_determinism x2_row2_swe_scope x2_row3_tau_epoch x2_scan_proxy_runaways \
         x2_rows456_incidents x2_row7_servecap x2_extra_commit_scope x2_extra_live_tool_audit x2_build_table; do
  "$PY" "$HERE/sec6e_guard_ablation/$s.py"
done

echo "=== sec6e_validity/sql_dbbench ==="
"$PY" "$HERE/sec6e_validity/sql_dbbench/st_sql_replay.py" --workers "$WORKERS"

echo "=== sec6e_validity/tau_db (st_tau_env_replay.py reads st_runs.csv from st_tau_replay.py) ==="
"$PY" "$HERE/sec6e_validity/tau_db/st_tau_replay.py"
"$PY" "$HERE/sec6e_validity/tau_db/st_tau_env_replay.py"
"$PY" "$HERE/sec6e_validity/tau_db/run_x1_drift_injection.py"

echo "=== sec6e_validity/web_wikipedia (from the recorded responses) ==="
W="$HERE/sec6e_validity/web_wikipedia"
rm -rf "$ROOT/temp/st_web_work"
"$PY" "$W/st_web_test_policies.py"
"$PY" "$W/st_web_extract.py"
"$PY" "$W/st_web_partA.py"
"$PY" "$W/st_web_diagnose.py" --offline
"$PY" "$W/st_web_revisions.py" --offline
"$PY" "$W/st_web_partA.py"
"$PY" "$W/st_web_sim.py" --seeds 40 --workers "$WORKERS"
"$PY" "$W/st_web_probe.py"
"$PY" "$W/st_web_within_task.py"

echo "=== sec6e_validity/swe_files, audit_impact, hidden_input ==="
"$PY" "$HERE/sec6e_validity/swe_files/st_swe_analyze.py"
"$PY" "$HERE/sec6e_validity/swe_files/swe_safe_reuse.py"
"$PY" "$HERE/sec6e_validity/audit_impact/audit_impact.py"
"$PY" "$HERE/sec6e_validity/hidden_input/humaneval_hidden_impact.py"

echo "=== fig15_drift (needs tau_db, sql_dbbench and swe_files above) ==="
"$PY" "$HERE/fig15_drift/drift_pertool_tau.py"
"$PY" "$HERE/fig15_drift/drift_pertool_swe.py"
"$PY" "$HERE/fig15_drift/paper_fig_drift.py"
echo done
