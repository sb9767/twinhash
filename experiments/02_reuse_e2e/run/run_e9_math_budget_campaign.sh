#!/bin/bash
# E9 math-cell rerun, now that a WolframAlpha AppID is registered -- done properly in one
# pass, inside a monthly budget of 2000 calls. Cells/arms: react_math
# {baseline,cache,t3only,joint}, reflexion_math the same, lats_math
# {baseline,t3only,joint} (T0-cache arm skipped -- T0's effect was already measured on
# lats_hotpotqa/humaneval, and math's wolfram budget is already tight). REPEAT=1.
#
# Pre-run estimate (based on measurement history, see the EST table + comments below):
# ~133 calls total. WOLFRAM_BUDGET_CAP=1800 leaves a wide margin, but the hard cap + a
# remaining-budget check before every call + an explicit checkpoint right after arm 1
# (react_math baseline) all stay in place regardless -- a defense in case the estimate is
# wrong.
#
# Three layers of safety:
#   1) Python level (agentbench_probe.py's _install_wolfram_budget_guard, enabled via the
#      WOLFRAM_BUDGET_CAP env var) -- a cross-process file counter; once the cap is hit,
#      that call doesn't even make the network request (the agent sees it as a tool error
#      and keeps going). This is the real hard limit.
#   2) this script's check_budget_or_abort -- "before" running each arm (or group of
#      arms), compares the remaining budget against that arm's estimate, and if it's
#      short, never even starts that arm and aborts the campaign (avoids wasting
#      GPU/time, the layer above the hard limit).
#   3) verify_math_arm.py -- in-band verification "after" each arm (cache arm's proxy
#      hit, memoize arm's P-Object hit, wolfram success rate) + an explicit
#      continue/abort decision logged right after arm 1.
#
# No concurrent execution: since this reuses run_e9_t0_matrix.sh/run_e9_t0_matrix_joint.sh
# as-is, every single call starts a fresh SGLang and tears it down again (isolation, with
# the kill_tree self-kill-guard fix already applied). Apply mem_guard from outside this
# script.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
TOOLS="$HERE"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
OUT="$RAW/e9_t0_matrix"
VERIFY="$TOOLS/verify_math_arm.py"
PY="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/AgentBench/.venv/bin/python"

export WOLFRAM_BUDGET_CAP="${WOLFRAM_BUDGET_CAP:-1800}"
WOLFRAM_DIR="$OUT/wolfram_budget"
export WOLFRAM_BUDGET_COUNTER="$WOLFRAM_DIR/counter.txt"
mkdir -p "$WOLFRAM_DIR"
# A fresh campaign, so start the counter at 0 (keeps it from mixing with leftover counts
# from an earlier test/campaign).
rm -f "$WOLFRAM_BUDGET_COUNTER" "$WOLFRAM_DIR/counter_log.jsonl"

# ---- Pre-run estimate (based on measurement history) ----
# react_math: all 6 completed runs across unified_matrix_14b (observe+memoize) and
#   e9_t0_matrix's baseline/cache/t3only r1+r2 made zero WolframAlpha calls (Calculator
#   only) -> 0.
# reflexion_math: same source as above, WolframAlpha=7 (baseline_r1/r2, t3only_r1/r2 are
#   all exactly 7 -- no sampling_temperature set means temperature 0.0, so deterministic).
#   T0(cache)/T3(joint) have no effect on the real call count (T0 only caches the LLM, and
#   T3 only matches when the tool name is exactly "wolframalpha" (lowercase) -- but
#   reflexion's tool is registered as "WolframAlpha" (capitalized), which doesn't match
#   SAFE_TOOLS, so even with memoize on, every call still goes through for real) -> all 4
#   arms are 7.
# lats_math: unified_matrix_14b(observe)=24, unified_energy_pairs run1=26, run2=33 --
#   varies since temperature=1.0 is a probabilistic search, so 40 is used with headroom
#   toward the upper end. T3 (joint/t3only) could in principle see a real memoize saving,
#   since LATS's wolfram tool is registered as "wolframalpha" (lowercase) and does match
#   SAFE_TOOLS (unconfirmed -- no memoize data exists for this, lost to an earlier hang),
#   so the budget estimate conservatively assumes no saving and uses the same 40 as
#   baseline.
declare -A EST=(
  [react_math:baseline]=0 [react_math:cache]=0 [react_math:t3only]=0 [react_math:joint]=0
  [reflexion_math:baseline]=7 [reflexion_math:cache]=7 [reflexion_math:t3only]=7 [reflexion_math:joint]=7
  [lats_math:baseline]=40 [lats_math:t3only]=40 [lats_math:joint]=40
)
TOTAL_EST=$(( 0+0+0+0 + 7+7+7+7 + 40+40+40 ))  # = 148

print_budget_table() {
  echo "[math-budget] ===== budget simulation (WOLFRAM_BUDGET_CAP=$WOLFRAM_BUDGET_CAP) ====="
  local running=0
  for cell in react_math reflexion_math lats_math; do
    for arm in baseline cache t3only joint; do
      local k="$cell:$arm"
      [ -n "${EST[$k]:-}" ] || continue
      running=$((running + EST[$k]))
      printf "[math-budget]   %-15s %-8s est=%-4s running=%s\n" "$cell" "$arm" "${EST[$k]}" "$running"
    done
  done
  echo "[math-budget] total_est=$TOTAL_EST, cap=$WOLFRAM_BUDGET_CAP, headroom=$((WOLFRAM_BUDGET_CAP - TOTAL_EST))"
}

wolfram_used() { [ -f "$WOLFRAM_BUDGET_COUNTER" ] && cat "$WOLFRAM_BUDGET_COUNTER" || echo 0; }

check_budget_or_abort() {  # check_budget_or_abort <label> <est1> [est2 ...]
  local label=$1; shift
  local est_sum=0
  for e in "$@"; do est_sum=$((est_sum + e)); done
  local used remaining
  used=$(wolfram_used)
  remaining=$((WOLFRAM_BUDGET_CAP - used))
  echo "[math-budget][$label] used=$used/$WOLFRAM_BUDGET_CAP remaining=$remaining this_estimate=$est_sum"
  if [ "$remaining" -lt "$est_sum" ]; then
    echo "[math-budget][$label] remaining budget ($remaining) < this estimate ($est_sum) -- aborting campaign"
    return 1
  fi
  return 0
}

verify_or_note() {  # verify_or_note <cell> <arm>
  "$PY" "$VERIFY" --cell "$1" --arm "$2" --repeat 1 --matrix-dir "$OUT" || \
    echo "[math-budget][$1/$2] verify_math_arm.py FAIL -- check the log (the campaign keeps going; only the first-arm checkpoint below can abort it)"
}

print_budget_table
echo "[math-budget] CAMPAIGN START"

# --- react_math baseline: must run alone, with a checkpoint right after ---
check_budget_or_abort "react_math/baseline" "${EST[react_math:baseline]}" || { echo "[math-budget] CAMPAIGN ABORTED (pre-check)"; exit 1; }
ONLY_CELLS=react_math ONLY_ARMS=baseline REPEATS=1 RUN_WEBSHOP=0 \
  bash "$TOOLS/run_e9_t0_matrix.sh" > "$OUT/mathcamp_react_math_baseline.log" 2>&1
echo "[math-budget][react_math/baseline] orchestrator exit=$?"
verify_or_note react_math baseline

USED_AFTER_ARM1=$(wolfram_used)
echo "[math-budget] ===== checkpoint: react_math baseline just completed ====="
echo "[math-budget] actually used=$USED_AFTER_ARM1 (estimate ${EST[react_math:baseline]}), cap=$WOLFRAM_BUDGET_CAP"
if [ "$USED_AFTER_ARM1" -ge "$WOLFRAM_BUDGET_CAP" ]; then
  echo "[math-budget] checkpoint decision: abort -- cap already reached"
  echo "[math-budget] CAMPAIGN ABORTED (checkpoint after arm 1)"
  exit 1
fi
echo "[math-budget] checkpoint decision: continue (remaining budget covers every other arm)"

# --- react_math: the remaining 3 arms ---
check_budget_or_abort "react_math/remaining" "${EST[react_math:cache]}" "${EST[react_math:t3only]}" "${EST[react_math:joint]}" || { echo "[math-budget] CAMPAIGN ABORTED"; exit 1; }
ONLY_CELLS=react_math ONLY_ARMS=cache REPEATS=1 RUN_WEBSHOP=0 \
  bash "$TOOLS/run_e9_t0_matrix.sh" > "$OUT/mathcamp_react_math_cache.log" 2>&1
echo "[math-budget][react_math/cache] orchestrator exit=$?"
verify_or_note react_math cache
ONLY_T3ONLY_CELLS=react_math ONLY_JOINT_CELLS=react_math REPEATS=1 \
  bash "$TOOLS/run_e9_t0_matrix_joint.sh" > "$OUT/mathcamp_react_math_t3joint.log" 2>&1
echo "[math-budget][react_math/t3only+joint] orchestrator exit=$?"
verify_or_note react_math t3only
verify_or_note react_math joint

# --- reflexion_math: all 4 arms ---
check_budget_or_abort "reflexion_math/baseline+cache" "${EST[reflexion_math:baseline]}" "${EST[reflexion_math:cache]}" || { echo "[math-budget] CAMPAIGN ABORTED"; exit 1; }
ONLY_CELLS=reflexion_math ONLY_ARMS="baseline cache" REPEATS=1 RUN_WEBSHOP=0 \
  bash "$TOOLS/run_e9_t0_matrix.sh" > "$OUT/mathcamp_reflexion_math_bc.log" 2>&1
echo "[math-budget][reflexion_math/baseline+cache] orchestrator exit=$?"
verify_or_note reflexion_math baseline
verify_or_note reflexion_math cache

check_budget_or_abort "reflexion_math/t3only+joint" "${EST[reflexion_math:t3only]}" "${EST[reflexion_math:joint]}" || { echo "[math-budget] CAMPAIGN ABORTED"; exit 1; }
ONLY_T3ONLY_CELLS=reflexion_math ONLY_JOINT_CELLS=reflexion_math REPEATS=1 \
  bash "$TOOLS/run_e9_t0_matrix_joint.sh" > "$OUT/mathcamp_reflexion_math_t3joint.log" 2>&1
echo "[math-budget][reflexion_math/t3only+joint] orchestrator exit=$?"
verify_or_note reflexion_math t3only
verify_or_note reflexion_math joint

# --- lats_math: baseline + t3only + joint (cache skipped) ---
check_budget_or_abort "lats_math/baseline" "${EST[lats_math:baseline]}" || { echo "[math-budget] CAMPAIGN ABORTED"; exit 1; }
ONLY_CELLS=lats_math ONLY_ARMS=baseline REPEATS=1 RUN_WEBSHOP=0 \
  bash "$TOOLS/run_e9_t0_matrix.sh" > "$OUT/mathcamp_lats_math_baseline.log" 2>&1
echo "[math-budget][lats_math/baseline] orchestrator exit=$?"
verify_or_note lats_math baseline

check_budget_or_abort "lats_math/t3only+joint" "${EST[lats_math:t3only]}" "${EST[lats_math:joint]}" || { echo "[math-budget] CAMPAIGN ABORTED"; exit 1; }
ONLY_T3ONLY_CELLS=lats_math ONLY_JOINT_CELLS=lats_math REPEATS=1 \
  bash "$TOOLS/run_e9_t0_matrix_joint.sh" > "$OUT/mathcamp_lats_math_t3joint.log" 2>&1
echo "[math-budget][lats_math/t3only+joint] orchestrator exit=$?"
verify_or_note lats_math t3only
verify_or_note lats_math joint

FINAL_USED=$(wolfram_used)
echo "[math-budget] ===== CAMPAIGN SUMMARY ====="
echo "[math-budget] wolfram total_used=$FINAL_USED / cap=$WOLFRAM_BUDGET_CAP (pre-run estimate=$TOTAL_EST)"
echo "[math-budget] CAMPAIGN ALL DONE"
