#!/usr/bin/env bash
# Runs 01_characterization's offline analysis in dependency order.
#
# Offline only: no GPU, no model load, no live network call. table1_benchmarks loads a
# Qwen3-14B TOKENIZER only (from results/raw/tokenizers/, CPU, no model weights).
#
# Honors TWINHASH_PROCESSED (see common/paths.py) so a verification run can write
# elsewhere, e.g.:
#   TWINHASH_PROCESSED=temp/regen/01_characterization ./experiments/01_characterization/run_offline.sh
#
# fig04 (fig4_draw_csv.py) reads table1_benchmarks' own output
# (PROCESSED/table1_benchmarks/bench_characterization_v2.csv), so table1 must run first.
# fig05's m2.py imports m1.py directly (not just its CSV), so m1 runs right before it.
# fig06/fig07 are independent of the others. fig02 has no offline step (Fig. 2's own
# data-collection scripts are live launchers -- see run/, and its frozen CSVs are
# committed directly under results/processed/fig02_hard_dag/; nothing to run here).
set -euo pipefail

PYTHON="${PYTHON:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[run_offline] table1_benchmarks (build_x5_benchmark_table_v2.py)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  "$PYTHON" "$HERE/table1_benchmarks/build_x5_benchmark_table_v2.py"

echo "[run_offline] fig03_latency_breakdown (build_latency_breakdown.py)"
"$PYTHON" "$HERE/fig03_latency_breakdown/build_latency_breakdown.py"

echo "[run_offline] fig04_call_counts (fig4_draw_csv.py) -- depends on table1_benchmarks above"
"$PYTHON" "$HERE/fig04_call_counts/fig4_draw_csv.py"

echo "[run_offline] fig05_duplicates (m1.py, then m2.py which imports it)"
"$PYTHON" -c "
import sys
sys.path.insert(0, '$HERE/_shared')
sys.path.insert(0, '$HERE/fig05_duplicates')
import m1
m1.build()
import m2
from common.figdata import load_pools
pools = load_pools()
m2.build(pools['pools_9'], pools['af14'])
"

echo "[run_offline] fig06_tool_determinism (tool_determinism.py)"
"$PYTHON" "$HERE/fig06_tool_determinism/tool_determinism.py"

echo "[run_offline] fig07_memory_pressure (m3.py)"
"$PYTHON" -c "
import sys
sys.path.insert(0, '$HERE/fig07_memory_pressure')
import m3
from common.figdata import load_pools
pools = load_pools()
m3.build(pools['tau'], pools['af7'])
"

echo "[run_offline] done"
