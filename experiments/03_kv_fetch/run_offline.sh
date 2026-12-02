#!/bin/bash
# Offline analysis for Fig. 11 (TTFT speedup by model size). No GPU, no model loading, no
# live network -- everything here reads already-recorded raw files or runs a closed-form
# formula. Honors TWINHASH_PROCESSED (set by the caller to redirect output for a
# verification run instead of overwriting results/processed/fig11_ttft_speedup/).
#
# Usage: experiments/03_kv_fetch/run_offline.sh
#        TWINHASH_PROCESSED=/path/to/regen experiments/03_kv_fetch/run_offline.sh
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"

# 1. fit_e5.py -- self-check of the 70B/405B power-law formula (prints and asserts only, no file output)
"$PYTHON" "$HERE/fit_e5.py"

# 2. build_fig11_points.py -- the actual Fig. 11 table (fig11_points.csv): verifies the
#    0.5B/8B/14B anchors against this server's own raw files, fills 70B/405B from fit_e5.py,
#    and records "measured on a separate run, raw records not in this repository" for the rest.
"$PYTHON" "$HERE/build_fig11_points.py"

# 3. e5.py -- older/secondary modeling pipeline (e5_model_scaling_modeled.csv/measured.csv).
#    Kept only as a historical record; its 70B/405B values (11.66x/42.82x) are NOT what
#    Fig. 11 draws (7.32x/13.3x come from fit_e5.py above instead) -- see e5.py's own
#    module docstring.
"$PYTHON" "$HERE/e5.py"

echo "[03_kv_fetch] run_offline.sh done"
