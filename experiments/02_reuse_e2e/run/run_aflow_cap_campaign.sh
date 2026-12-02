#!/bin/bash
# AFlow HotpotQA serving-cap sweep: measures 3 paired conditions in the same server session.
#   A) baseline x3 + joint (K=2 cap) x3   -> e10_aflow_cap2/
#   B) joint (uncapped, default breaker 25/60s) x3 -> e10_aflow_capinf/ (baseline is shared from A)
# Purpose: (1) decide whether AFlow HotpotQA's quality drop (-0.19, joint n=2) is noise or
#          real diversity damage, via a fresh uncapped rep, (2) whether K=2 fixes it, plus
#          the time/energy cost -- isomorphic to the AB-MCTS sweep.
# Reflects a measured incident: removes any stale :8020 proxy before starting, and
# propagates rc honestly (never masked by echo).
# Completion marker: "[aflow-cap] ALL DONE rc=..". Server is B2_SGLang (:8010, 8192ctx) --
# this runner never starts it.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
AB="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/AgentBench"
R2="${TWINHASH_RAW:-$ROOT/results/raw}"
mkdir -p "$R2"
eval "$(sed -n '/^kill_tree() {/,/^}/p' "$HERE/run_e9_t0_matrix.sh")"

# Removes stale proxies (measured incident on the first cap2 run: a leftover :8020 from a
# previous run made the arms die with PORT MISMATCH)
for _p in $(ss -ltnp 2>/dev/null | grep ":8020 " | grep -oP 'pid=\K[0-9]+'); do
  echo "[aflow-cap] removing stale proxy pid=$_p"; kill -9 "$_p" 2>/dev/null; done
sleep 2

MODEL=Qwen/Qwen3-14B SERVED_MODEL=qwen3-14b PORT=8010 MEM_FRACTION=0.75 \
  bash "$AB/scripts/start_official_backend.sh" B2_SGLang > "$R2/aflow_cap_sglang.log" 2>&1 &
SRV=$!
td(){ local o; o=$(ss -ltnp 2>/dev/null | grep -oP "127\.0\.0\.1:8010.*pid=\K[0-9]+" | head -1)
  [ -n "$o" ] && kill_tree "$o"; kill_tree "$SRV"; wait 2>/dev/null; }
trap td EXIT
w=0; until curl -fsS -X POST http://127.0.0.1:8010/flush_cache >/dev/null 2>&1; do
  kill -0 "$SRV" 2>/dev/null || { echo "[aflow-cap] sglang died"; exit 1; }
  sleep 15; w=$((w+15)); [ $w -ge 2400 ] && { echo "[aflow-cap] boot timeout"; exit 1; }; done
echo "[aflow-cap] sglang ready (${w}s)"

RC=0
echo "[aflow-cap] === A) baseline+joint, K=2 ==="
T0_LIVELOCK_HIT_MAX=2 T0_LIVELOCK_WINDOW_S=3600 \
  OUT_OVERRIDE=$R2/e10_aflow_cap2 CAMPAIGN=v2 BENCHES="HotpotQA" \
  ARMS_ONLY=both REPEATS=3 REP_START=1 \
  bash "$HERE/run_aflow_cells.sh" > "$R2/aflow_cap2.log" 2>&1
a=$?; echo "[aflow-cap] A rc=$a"; [ $a -ne 0 ] && RC=1

echo "[aflow-cap] === B) joint uncapped (default breaker) ==="
OUT_OVERRIDE=$R2/e10_aflow_capinf CAMPAIGN=v2 BENCHES="HotpotQA" \
  ARMS_ONLY=joint REPEATS=3 REP_START=1 \
  bash "$HERE/run_aflow_cells.sh" > "$R2/aflow_capinf.log" 2>&1
b=$?; echo "[aflow-cap] B rc=$b"; [ $b -ne 0 ] && RC=1

td; trap - EXIT
echo "[aflow-cap] ALL DONE rc=$RC"
exit $RC
