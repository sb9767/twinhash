#!/bin/bash
# SWE main-run chain: wait for the llmcompiler_math cell to finish -> confirm the GPU is
# idle -> 15-instance observe run
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
until grep -q "ALL DONE" "$RAW/llmcompiler_math_cell/orchestrator.log" 2>/dev/null; do sleep 60; done
IDLE=0
while [ $IDLE -lt 2 ]; do
  M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$M" -lt 2000 ]; then IDLE=$((IDLE+1)); else IDLE=0; fi
  sleep 60
done
echo "[swe-main] starting 15-instance run"
INSTANCE_IDS="astropy__astropy-12907 django__django-10914 matplotlib__matplotlib-18869 mwaskom__seaborn-2848 pallets__flask-4045 psf__requests-1963 pydata__xarray-3364 pylint-dev__pylint-5859 pytest-dev__pytest-11143 scikit-learn__scikit-learn-10297 sphinx-doc__sphinx-10325 sympy__sympy-11400 django__django-10924 sympy__sympy-11870 scikit-learn__scikit-learn-10508" \
  bash "$HERE/run_swe_smoke.sh"
echo "[swe-main] ALL DONE rc=$?"
