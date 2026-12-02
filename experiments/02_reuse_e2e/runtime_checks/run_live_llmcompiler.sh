#!/bin/bash
# Live launcher for ONE cell (default llmcompiler_hotpotqa), arms baseline,
# t3only, and t3only_noaudit (T0_CACHE=off + --p-object-mode off / memoize /
# memoize+P_OBJECT_AUDIT_P=0), mirroring a prior joint-matrix campaign
# script's t3only arm as closely as possible. Differences from that script,
# all intentional:
#   - one cell at a time (CELL env var, default llmcompiler_hotpotqa), plus
#     a same-day baseline arm interleaved per repeat so the tool-time and
#     e2e reductions are paired.
#   - runs this repo's src/integration/agentbench_probe.py (the revised
#     runtime), not third_party/AgentBench/scripts/agentbench_probe.py.
#   - writes under RAW/live_<cell>/ instead of RAW/e9_t0_matrix/.
#   - adds a pre-flight check (below) that refuses to start if a GPU compute
#     process is already running or ports 8010/8020 are already bound, since
#     the original leaves that as a precondition the operator checks by hand.
#   - an optional third arm, t3only_noaudit: same as t3only, but with the
#     continuous-audit default (P_OBJECT_AUDIT_P=0.05) turned back off, to
#     isolate task-scoped reuse from audit overhead -- not in ARMS's default
#     set, so existing (baseline/t3only, cell=llmcompiler_hotpotqa) behavior
#     is unchanged unless explicitly requested.
#
# Live launcher: starts an SGLang server and drives an AgentBench cell against it.
#
# Usage:
#   experiments/02_reuse_e2e/runtime_checks/run_live_llmcompiler.sh
# Env overrides: CELL (default llmcompiler_hotpotqa), ARMS (default
# "baseline t3only"; add t3only_noaudit to also run that arm), REPEATS
# (default 2), RUN_TIMEOUT (default 3600 seconds).
#
# CONFIG (an AgentBench config yaml pointing the agent at the T0 proxy port) and
# ENERGY_MON (a GPU/CPU energy-sampling wrapper) live under experiments/02_reuse_e2e/run/.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/runtime_checks -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
AB="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/AgentBench"
# AgentBench interpreter: the venv from envs/agentbench.txt. Set AGENTBENCH_PYTHON
# if it is not at third_party/AgentBench/.venv. The probes import this repo's
# src/oit package, so src goes on PYTHONPATH.
PYAB="${AGENTBENCH_PYTHON:-$AB/.venv/bin/python}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PROXY="$ROOT/src/oit/response_proxy.py"                           # this repo's copy (session-scoped response key)
CONFIG="${CONFIG:-$ROOT/experiments/02_reuse_e2e/run/qwen3_14b_e9_proxy.yaml}"
ENERGY_MON="${ENERGY_MON:-$ROOT/experiments/02_reuse_e2e/run/run_with_gpu_cpu_energy_monitor.py}"
PROBE="$ROOT/src/integration/agentbench_probe.py"
CELL="${CELL:-llmcompiler_hotpotqa}"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
OUT="$RAW/live_${CELL}"
SGLANG_PORT=8010
PROXY_PORT=8020
REPEATS="${REPEATS:-2}"
ARMS="${ARMS:-baseline t3only}"   # interleaved per repeat, same day
RUN_TIMEOUT="${RUN_TIMEOUT:-3600}"
mkdir -p "$OUT"

# --- pre-flight: refuse to start if the GPU or these ports are already busy.
# A prior joint-matrix campaign script documented this as something the
# operator must check by hand before launching (its own header: "make sure
# SGLang :8010 is free and nvidia-smi is clear before starting"); this
# launcher checks it itself instead of trusting that. ---
preflight() {
  local compute_apps
  compute_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
  if [ "${compute_apps:-0}" -gt 0 ]; then
    echo "[run_live_llmcompiler] refusing to start: nvidia-smi already shows $compute_apps GPU compute process(es) running" >&2
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1 >&2
    return 1
  fi
  local port
  for port in "$SGLANG_PORT" "$PROXY_PORT"; do
    if ss -ltn 2>/dev/null | grep -q ":$port "; then
      echo "[run_live_llmcompiler] refusing to start: port $port is already bound" >&2
      ss -ltnp 2>/dev/null | grep ":$port " >&2
      return 1
    fi
  done
  return 0
}
preflight || exit 1

# --- kill_tree: identical reasoning to the prior joint-matrix campaign
# script's own (start_official_backend.sh forks compile_worker/scheduler/
# detokenizer children that setproctitle renames, so name-matching can't
# find them, and a plain `kill $PID` only reaches the one process,
# orphaning the rest holding GPU memory -- kill the whole process group
# instead. Defensive guard: if the target's PGID equals this script's own
# PGID, do NOT group-kill, or this launcher would kill itself before it can
# print its own completion marker). ---
kill_tree() {
  local pid=$1
  [ -n "$pid" ] || return 0
  local pgid
  pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
  if [ -z "$pgid" ]; then
    kill -9 "$pid" 2>/dev/null
    return
  fi
  local my_pgid
  my_pgid=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
  if [ -n "$my_pgid" ] && [ "$pgid" = "$my_pgid" ]; then
    echo "[kill_tree] pgid=$pgid == caller's own pgid -- refusing group-kill (self-kill guard), killing pid=$pid only" >&2
    kill -9 "$pid" 2>/dev/null
    return
  fi
  kill -9 -- "-$pgid" 2>/dev/null
}

# setsid: new session/group, separate from this launcher's own (see kill_tree
# above -- this script itself may be started under setsid too, in which case
# it is its own group leader, and the server must not share that group).
setsid env MODEL=Qwen/Qwen3-14B SERVED_MODEL=qwen3-14b PORT=$SGLANG_PORT MEM_FRACTION=0.75 \
  bash "$AB/scripts/start_official_backend.sh" B2_SGLang \
  > "$OUT/sglang_server.log" 2>&1 &
SRV=$!

PROXY_PID=""
cleanup() {
  [ -n "$PROXY_PID" ] && kill -9 "$PROXY_PID" 2>/dev/null
  [ -n "$SRV" ] && kill_tree "$SRV"
  wait 2>/dev/null
}
trap cleanup EXIT

waited=0
until curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1; do
  kill -0 "$SRV" 2>/dev/null || { echo "[run_live_llmcompiler] sglang died during startup"; exit 1; }
  sleep 15; waited=$((waited + 15))
  [ $waited -ge 2400 ] && { echo "[run_live_llmcompiler] sglang startup timeout (${waited}s)"; exit 1; }
done
echo "[run_live_llmcompiler] sglang ready (${waited}s)"

# T0_CACHE is fixed by env at proxy startup, so switching arms means
# restarting the proxy -- the restart itself doubles as "cache reset".
start_proxy() {
  local mode=$1 log=$2
  T0_CACHE="$mode" T0_LISTEN_HOST=127.0.0.1 T0_LISTEN_PORT=$PROXY_PORT \
    T0_UPSTREAM_BASE="http://127.0.0.1:$SGLANG_PORT" T0_LOG_PATH="$log" \
    "$PYAB" "$PROXY" > "$OUT/proxy_current.log" 2>&1 &
  PROXY_PID=$!
  local waited=0
  until curl -fsS "http://127.0.0.1:$PROXY_PORT/__t0_health" >/dev/null 2>&1; do
    kill -0 "$PROXY_PID" 2>/dev/null || { echo "[run_live_llmcompiler] proxy(mode=$mode) died on startup"; return 1; }
    sleep 1; waited=$((waited + 1))
    [ $waited -ge 60 ] && { echo "[run_live_llmcompiler] proxy(mode=$mode) startup timeout"; return 1; }
  done
  # Verify the process actually bound to PROXY_PORT is the one we just
  # started -- if a stale proxy from an earlier run survived a plain
  # SIGTERM, it would keep serving in its OLD mode underneath us.
  local bound_pid
  bound_pid=$(ss -ltnp 2>/dev/null | grep ":$PROXY_PORT " | grep -oP 'pid=\K[0-9]+' | head -1)
  if [ -n "$bound_pid" ] && [ "$bound_pid" != "$PROXY_PID" ]; then
    echo "[run_live_llmcompiler] proxy PORT MISMATCH: started pid=$PROXY_PID but :$PROXY_PORT is actually pid=$bound_pid -- stale proxy still alive. Killing it and failing this arm" >&2
    kill -9 "$bound_pid" 2>/dev/null
    kill -9 "$PROXY_PID" 2>/dev/null
    PROXY_PID=""
    return 1
  fi
  kill -0 "$PROXY_PID" 2>/dev/null || { echo "[run_live_llmcompiler] proxy(mode=$mode) died right after healthcheck (race)"; return 1; }
}

stop_proxy() {
  if [ -n "$PROXY_PID" ]; then
    kill -9 "$PROXY_PID" 2>/dev/null
    wait "$PROXY_PID" 2>/dev/null
  fi
  PROXY_PID=""
}

# label=baseline        -> T0_CACHE=off + --p-object-mode off      (same-day reference)
# label=t3only          -> T0_CACHE=off + --p-object-mode memoize  (revised tool reuse)
# label=t3only_noaudit  -> same as t3only, with P_OBJECT_AUDIT_P=0 (audits off;
#                          isolates task-scoped reuse from the new audit default)
run_arm() {
  local label=$1 pobject_mode=$2 repeat=$3 audit_p=${4:-}
  local arm_dir="$OUT/${label}_r${repeat}"
  mkdir -p "$arm_dir"
  curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1 \
    || echo "[run_live_llmcompiler][r$repeat] sglang flush_cache failed (continuing)"
  start_proxy off "$arm_dir/proxy_log.jsonl" || return 1

  echo "[run_live_llmcompiler][$label][r$repeat] starting (T0_CACHE=off, p-object-mode=$pobject_mode${audit_p:+, P_OBJECT_AUDIT_P=$audit_p})"
  local cmd=(
    timeout "$RUN_TIMEOUT" "$PYAB" "$PROBE"
    --agent "$CELL" --config "$CONFIG"
    --output-csv "$arm_dir/results.csv"
    --backend-label "T0_${label}"
    --model-label qwen3-14b --samples-label n10
    --experiment-run "$repeat"
    --p-object-mode "$pobject_mode" --canonical-prefix-mode off
  )
  if [ -n "$audit_p" ]; then
    cmd=(env "P_OBJECT_AUDIT_P=$audit_p" "${cmd[@]}")
  fi
  ( cd "$AB" && "$PYAB" "$ENERGY_MON" \
      --out "$arm_dir/energy.csv" --samples-out "$arm_dir/energy_samples.csv" \
      --idle-seconds 3 --sample-interval 0.2 \
      -- "${cmd[@]}" \
  ) > "$arm_dir/run.log" 2>&1
  local status=$?

  stop_proxy
  if [ $status -ne 0 ]; then
    echo "[run_live_llmcompiler][$label][r$repeat] FAILED status=$status -- tail:"
    tail -25 "$arm_dir/run.log"
  else
    echo "[run_live_llmcompiler][$label][r$repeat] done"
  fi
  return $status
}

FAIL_COUNT=0
for repeat in $(seq 1 "$REPEATS"); do
  for arm in $ARMS; do
    case "$arm" in
      baseline)       run_arm baseline off "$repeat" || FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
      t3only)         run_arm t3only memoize "$repeat" || FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
      t3only_noaudit) run_arm t3only_noaudit memoize "$repeat" 0 || FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
    esac
  done
done

kill_tree "$SRV"
wait 2>/dev/null
echo "[run_live_llmcompiler] fail_count=$FAIL_COUNT"
echo "[run_live_llmcompiler] ALL DONE"
[ "$FAIL_COUNT" -eq 0 ]
