#!/bin/bash
# tau-bench live E2E paired campaign (fills in the table 6 tau n/a cells):
#   {retail, airline} x {baseline(observe, T0 off), joint(memoize, T0 on)} x REPS
#   Qwen3-14B (SGLang :8010) + T0 proxy (:8021, restarted per arm) + GPU/CPU energy monitor.
# Safety rule: 14B hard limit, mem_guard applied from outside, teardown via an ss
# port-ownership check + kill_tree.
# Completion marker: "[tau-e2e] ALL DONE" in the log.
# SMOKE=1 -> retail only, IDS="0", REPS=1 (wiring check).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
THIRD_PARTY="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}"
TAU="$THIRD_PARTY/tau-bench"
OUT="${TWINHASH_RAW:-$ROOT/results/raw}/tau_e2e_pairs"
SGLANG_PORT=8010
PROXY_PORT=8021
SGLANG_SOURCE="$THIRD_PARTY/sglang/python"
SERVING_PY="${TWINHASH_SERVING_PYTHON:-python3}"   # proxy, energy monitor, tau probe
# The SGLang server runs in its own environment (envs/sglang_server.txt): set
# SGLANG_PYTHON to its interpreter, or SERVER_ENV to its conda env name.
if [[ -n "${SGLANG_PYTHON:-}" ]]; then
  SGLANG_CMD=("$SGLANG_PYTHON")
else
  SGLANG_CMD=(conda run --no-capture-output -n "${SERVER_ENV:-kvflow_sglang}" python)
fi
PROXY="$ROOT/src/oit/response_proxy.py"
ENERGY_MON="$HERE/run_with_gpu_cpu_energy_monitor.py"
PROBE="$ROOT/src/integration/tau_probe.py"
REPS="${REPS:-2}"
IDS="${IDS:-0 1 2 3 4 5 6 7 8 9}"
ENVS="${ENVS:-retail airline}"
RUN_TIMEOUT="${RUN_TIMEOUT:-3600}"
if [[ "${SMOKE:-0}" == "1" ]]; then ENVS="retail"; IDS="0"; REPS=1; fi
mkdir -p "$OUT"

kill_tree() {
  local pid=$1; [ -n "$pid" ] || return 0
  local pgid; pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
  if [ -z "$pgid" ]; then kill -9 "$pid" 2>/dev/null; return; fi
  local my; my=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
  if [ -n "$my" ] && [ "$pgid" = "$my" ]; then kill -9 "$pid" 2>/dev/null; return; fi
  kill -9 -- "-$pgid" 2>/dev/null
}

# 1) SGLang Qwen3-14B (the same canonical settings used elsewhere in this project)
PYTHONPATH="$SGLANG_SOURCE:${PYTHONPATH:-}" setsid "${SGLANG_CMD[@]}" \
  -m sglang.launch_server \
  --model-path Qwen/Qwen3-14B --served-model-name qwen3-14b \
  --host 127.0.0.1 --port "$SGLANG_PORT" --trust-remote-code \
  --context-length 40960 --reasoning-parser qwen3 --enable-metrics \
  --mem-fraction-static 0.75 --max-total-tokens 40960 \
  > "$OUT/sglang_server.log" 2>&1 &
SRV=$!

PROXY_PID=""
teardown() {
  [ -n "$PROXY_PID" ] && kill -9 "$PROXY_PID" 2>/dev/null
  local owner
  owner=$(ss -ltnp 2>/dev/null | grep -oP "127\.0\.0\.1:$SGLANG_PORT.*pid=\K[0-9]+" | head -1)
  [ -n "$owner" ] && kill_tree "$owner"
  kill_tree "$SRV"
  wait 2>/dev/null
}
trap teardown EXIT

waited=0
until curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1; do
  kill -0 "$SRV" 2>/dev/null || { echo "[tau-e2e] sglang died during startup"; exit 1; }
  sleep 15; waited=$((waited + 15))
  [ $waited -ge 2400 ] && { echo "[tau-e2e] sglang startup timeout"; exit 1; }
done
echo "[tau-e2e] sglang ready (${waited}s)"

# Proxy: the same E9-canonical double defense (SIGKILL stop + an ss PID check)
stop_proxy() { [ -n "$PROXY_PID" ] && kill -9 "$PROXY_PID" 2>/dev/null; PROXY_PID=""; sleep 1; }
start_proxy() {
  local mode=$1 log=$2
  T0_CACHE="$mode" T0_LISTEN_HOST=127.0.0.1 T0_LISTEN_PORT=$PROXY_PORT \
    T0_UPSTREAM_BASE="http://127.0.0.1:$SGLANG_PORT" T0_LOG_PATH="$log" \
    "$SERVING_PY" "$PROXY" > "$OUT/proxy_current.log" 2>&1 &
  PROXY_PID=$!
  local waited=0
  until curl -fsS "http://127.0.0.1:$PROXY_PORT/__t0_health" >/dev/null 2>&1; do
    kill -0 "$PROXY_PID" 2>/dev/null || { echo "[tau-e2e] proxy died on startup"; return 1; }
    sleep 1; waited=$((waited + 1))
    [ $waited -ge 60 ] && { echo "[tau-e2e] proxy startup timeout"; return 1; }
  done
  local bound
  bound=$(ss -ltnp 2>/dev/null | grep ":$PROXY_PORT " | grep -oP 'pid=\K[0-9]+' | head -1)
  if [ "$bound" != "$PROXY_PID" ]; then
    echo "[tau-e2e] proxy PID mismatch (bound=$bound mine=$PROXY_PID) -- killing both"
    [ -n "$bound" ] && kill -9 "$bound" 2>/dev/null
    stop_proxy; return 1
  fi
  return 0
}

OVERALL=0
for env in $ENVS; do
  for arm in ${ARMS:-baseline joint}; do
    CAPV=""; WINV=""
    case "$arm" in
      baseline)   mode=observe; t0mode=off ;;
      joint)      mode=memoize; t0mode=on ;;
      t3only)     mode=memoize; t0mode=off ;;   # pure tool-layer E2E contribution
      joint_cap2) mode=memoize; t0mode=on; CAPV=2; WINV=3600 ;;  # blocks a retry-loop runaway (hit<=2/key per run)
      *) echo "[tau-e2e] unknown arm $arm"; continue ;;
    esac
    for rep in $(seq "${REP_START:-1}" "$REPS"); do
      d="$OUT/$env/${arm}_r${rep}"
      mkdir -p "$d"
      echo "[tau-e2e] === $env $arm r$rep (probe=$mode T0=$t0mode) ==="
      curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1
      stop_proxy
      if [ -n "$CAPV" ]; then
        T0_LIVELOCK_HIT_MAX=$CAPV T0_LIVELOCK_WINDOW_S=$WINV start_proxy "$t0mode" "$d/proxy_log.jsonl" || { echo "[tau-e2e] $env $arm r$rep FAILED(proxy)"; OVERALL=1; continue; }
      else
        start_proxy "$t0mode" "$d/proxy_log.jsonl" || { echo "[tau-e2e] $env $arm r$rep FAILED(proxy)"; OVERALL=1; continue; }
      fi
      timeout "$RUN_TIMEOUT" "$SERVING_PY" "$ENERGY_MON" \
        --out "$d/energy.csv" --samples-out "$d/energy_samples.csv" -- \
        env OPENAI_API_BASE="http://127.0.0.1:$PROXY_PORT/v1" \
            OPENAI_BASE_URL="http://127.0.0.1:$PROXY_PORT/v1" \
            OPENAI_API_KEY="EMPTY" TAU_BENCH_MAX_TOKENS=512 \
            PYTHONPATH="$TAU" \
            TAU_ENV="$env" TAU_TASK_IDS="$IDS" TAU_MODEL="qwen3-14b" \
            TAU_LOG_DIR="$d/tau_logs" TAU_PROBE_MODE="$mode" \
            TAU_EVENTS_JSONL="$d/results.events.jsonl" \
            TAU_RESULTS_CSV="$d/results.csv" \
        "$SERVING_PY" "$PROBE" > "$d/run.log" 2>&1
      st=$?
      echo "[tau-e2e] $env $arm r$rep rc=$st"
      tail -2 "$d/run.log" 2>/dev/null
      [ $st -ne 0 ] && OVERALL=1
      stop_proxy
    done
  done
done

teardown
trap - EXIT
echo "[tau-e2e] ALL DONE rc=$OVERALL"
exit $OVERALL
