#!/bin/bash
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
AB="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/AgentBench"
# CAP: per-key serving cap (1=reuse a sample only once, 2=up to twice). Once the cap is
# exceeded, forces a fresh decode and replaces the stored sample -> diversity never gets
# stuck on one sample.
CAP="${CAP:-2}"
OUT="${TWINHASH_RAW:-$ROOT/results/raw}/abmcts_cap${CAP}_probe"
mkdir -p "$OUT"
# If a previous run's proxy is still holding :8020, the runner fails that arm with PORT
# MISMATCH (measured: the first cap2 run lost 2 joint arms exactly this way). Always clear
# it before starting.
for _p in $(ss -ltnp 2>/dev/null | grep ":8020 " | grep -oP 'pid=\K[0-9]+'); do
  echo "[cap] removing stale proxy pid=$_p"; kill -9 "$_p" 2>/dev/null; done
sleep 2
eval "$(sed -n '/^kill_tree() {/,/^}/p' "$HERE/run_e9_t0_matrix.sh")"
MODEL=Qwen/Qwen3-14B SERVED_MODEL=qwen3-14b PORT=8010 MEM_FRACTION=0.75 \
  bash "$AB/scripts/start_official_backend.sh" B2_SGLang > "$OUT/sglang.log" 2>&1 &
SRV=$!
td(){ local o; o=$(ss -ltnp 2>/dev/null | grep -oP "127\.0\.0\.1:8010.*pid=\K[0-9]+" | head -1)
  [ -n "$o" ] && kill_tree "$o"; kill_tree "$SRV"; wait 2>/dev/null; }
trap td EXIT
w=0; until curl -fsS -X POST http://127.0.0.1:8010/flush_cache >/dev/null 2>&1; do
  kill -0 "$SRV" 2>/dev/null || { echo "[cap$CAP] sglang died"; exit 1; }
  sleep 15; w=$((w+15)); [ $w -ge 2400 ] && exit 1; done
echo "[cap$CAP] sglang ready"
# joint arm only, 3 reps, per-key serving cap 2 (the proxy env is inherited by the proxy
# the abmcts runner itself starts)
T0_LIVELOCK_HIT_MAX=$CAP T0_LIVELOCK_WINDOW_S=3600 \
  OUT="$OUT" WORKLOADS=math REP_START=1 REPEATS=3 \
  bash "$HERE/run_abmcts_cells.sh" > "$OUT/orchestrator.log" 2>&1
RC=$?; echo "[cap$CAP] abmcts rc=$RC"
td; trap - EXIT
echo "[cap$CAP] ALL DONE rc=$RC"
exit $RC
