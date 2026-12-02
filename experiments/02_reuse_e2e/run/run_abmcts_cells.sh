#!/bin/bash
# E10 extension: AB-MCTS (Sakana treequest) runner -- duplicates run_e10_width_sweep.sh's
# pattern, but runs src/integration/abmcts_probe.py (treequest ABMCTSA) instead of LATS's
# fixed-width iteration loop. What keeps this comparable to official LATS is that the
# env/tool/prompt are LATS's own, unmodified -- this launcher only changes the T0 proxy mode
# and the OIT mode (arm).
#
# Differences from run_e10_width_sweep.sh:
#   - does not start the sglang server itself -- assumes it is already up on :8010 (the
#     caller's responsibility). Only does one flush_cache healthcheck before starting, and
#     exits immediately if that is not up.
#   - no CONFIG yaml -- abmcts_probe.py takes CLI arguments only.
#   - WORKLOADS (hotpotqa/math/humaneval) instead of WIDTH_CELLS; there is no
#     n_generate_sample sweep concept (AB-MCTS decides its own width).
#
# Safety/lessons (same ones already verified in run_e9_t0_matrix_joint.sh /
# run_e10_width_sweep.sh):
#   - the proxy is restarted per arm (= cache reset), SIGKILL + an ss port-ownership check
#     (blocks a stale proxy from serving silently under a new arm).
#   - in-band guard: each arm's own proxy_log traffic must be > 0 (blocks a silent bypass).
#   - 14B and under only. Run this script under mem_guard.
#   - math: a WOLFRAM_BUDGET_CAP guard (both arms) + P_OBJECT_NO_SINGLEFLIGHT=1 on the
#     memoize arm only (fixes a nested-memoize deadlock -- see oit/runtime.py's
#     OITRuntime.wait()). NEVER set this for hotpotqa -- single-flight coalescing is what
#     keeps its live-web search loop from running away.
#
# Usage:
#   SMOKE=1 REPEATS=1 bash run_abmcts_cells.sh                # 2 tasks, budget 20
#   REPEATS=2 bash run_abmcts_cells.sh                         # full run (10 tasks, budget 80)
#   WORKLOADS=hotpotqa REPEATS=1 bash run_abmcts_cells.sh      # one workload only
#
# Live launcher: drives an AgentBench cell against an already-running SGLang server.
#
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
AB="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/AgentBench"
# AgentBench interpreter: the venv from envs/agentbench.txt. Set AGENTBENCH_PYTHON
# if it is not at third_party/AgentBench/.venv. The probes import this repo's
# src/oit package, so src goes on PYTHONPATH.
PYAB="${AGENTBENCH_PYTHON:-$AB/.venv/bin/python}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PROXY="$ROOT/src/oit/response_proxy.py"
PROBE="$ROOT/src/integration/abmcts_probe.py"
ENERGY_MON="$HERE/run_with_gpu_cpu_energy_monitor.py"
SGLANG_PORT=8010
PROXY_PORT=8020
MODEL_LABEL="${MODEL_LABEL:-qwen3-14b}"
REPEATS="${REPEATS:-2}"
RUN_TIMEOUT="${RUN_TIMEOUT:-3600}"
WORKLOADS="${WORKLOADS:-hotpotqa math humaneval}"
SMOKE="${SMOKE:-0}"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
OUT="${OUT:-$RAW/abmcts_probe}"
mkdir -p "$OUT"

if [ "$SMOKE" = "1" ]; then
  TASK_INDICES="${TASK_INDICES:-0-1}"
  BUDGET="${BUDGET:-20}"
  REPEATS=1
  echo "[abmcts] SMOKE MODE: task-indices=$TASK_INDICES budget=$BUDGET repeats=1"
else
  TASK_INDICES="${TASK_INDICES:-0-9}"
  BUDGET="${BUDGET:-80}"
fi

# math cell only: a Wolfram key + budget guard (once the cap is hit, the tool returns an
# error with no network request, no crash). API keys come from the environment only -- no
# .env file is read here; the caller must export WOLFRAM_ALPHA_APPID itself when "math" is
# one of WORKLOADS.
case " $WORKLOADS " in
  *" math "*)
    if [ -z "${WOLFRAM_ALPHA_APPID:-}" ]; then
      echo "[abmcts] WORKLOADS includes math: WOLFRAM_ALPHA_APPID must be set in the environment (no .env file is read here)" >&2
      exit 1
    fi
    ;;
esac
WOLFRAM_CAP="${WOLFRAM_CAP:-1500}"
WOLFRAM_COUNTER_DIR=$OUT/wolfram_budget
mkdir -p "$WOLFRAM_COUNTER_DIR"

kill_tree() {
  local pid=$1
  [ -n "$pid" ] || return 0
  local pgid
  pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
  if [ -z "$pgid" ]; then kill -9 "$pid" 2>/dev/null; return; fi
  local my_pgid
  my_pgid=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
  if [ -n "$my_pgid" ] && [ "$pgid" = "$my_pgid" ]; then
    echo "[kill_tree] pgid==self -- refusing group-kill (self-kill guard), killing pid=$pid only" >&2
    kill -9 "$pid" 2>/dev/null; return
  fi
  kill -9 -- "-$pgid" 2>/dev/null
}

# This script never starts the server itself (assumes it is already up on :8010) -- only
# one healthcheck.
if ! curl -fsS -m 10 -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1; then
  echo "[abmcts] sglang server is not responding on :$SGLANG_PORT (this script never starts it -- the caller must bring it up first). Aborting." >&2
  exit 1
fi
echo "[abmcts] sglang reachable at :$SGLANG_PORT"

PROXY_PID=""
cleanup() {
  [ -n "$PROXY_PID" ] && kill -9 "$PROXY_PID" 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT

start_proxy() {
  local mode=$1 log=$2
  T0_CACHE="$mode" T0_LISTEN_HOST=127.0.0.1 T0_LISTEN_PORT=$PROXY_PORT \
    T0_UPSTREAM_BASE="http://127.0.0.1:$SGLANG_PORT" T0_LOG_PATH="$log" \
    "$PYAB" "$PROXY" > "$OUT/proxy_current.log" 2>&1 &
  PROXY_PID=$!
  local w=0
  until curl -fsS "http://127.0.0.1:$PROXY_PORT/__t0_health" >/dev/null 2>&1; do
    kill -0 "$PROXY_PID" 2>/dev/null || { echo "[abmcts] proxy($mode) died on startup"; return 1; }
    sleep 1; w=$((w + 1)); [ $w -ge 60 ] && { echo "[abmcts] proxy($mode) startup timeout"; return 1; }
  done
  local bound
  bound=$(ss -ltnp 2>/dev/null | grep ":$PROXY_PORT " | grep -oP 'pid=\K[0-9]+' | head -1)
  if [ -n "$bound" ] && [ "$bound" != "$PROXY_PID" ]; then
    echo "[abmcts] proxy PORT MISMATCH (stale proxy pid=$bound) -- killing it and failing this arm" >&2
    kill -9 "$bound" "$PROXY_PID" 2>/dev/null; PROXY_PID=""; return 1
  fi
  kill -0 "$PROXY_PID" 2>/dev/null || { echo "[abmcts] proxy($mode) died post-healthcheck"; return 1; }
}
stop_proxy() { [ -n "$PROXY_PID" ] && { kill -9 "$PROXY_PID" 2>/dev/null; wait "$PROXY_PID" 2>/dev/null; }; PROXY_PID=""; }

run_arm() {
  local workload=$1 label=$2 t0_mode=$3 pobject_mode=$4 repeat=$5
  local arm_dir="$OUT/$workload/${label}_r${repeat}"
  if [ "${SKIP_DONE:-1}" = "1" ] && [ -s "$arm_dir/results.csv" ]; then
    echo "[abmcts][$workload][r$repeat][$label] SKIP (results.csv already exists)"
    return 0
  fi
  mkdir -p "$arm_dir"
  curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1 \
    || echo "[abmcts][$workload][r$repeat][$label] flush_cache failed (continuing)"
  start_proxy "$t0_mode" "$arm_dir/proxy_log.jsonl" || return 1

  echo "[abmcts][$workload][r$repeat][$label] starting (budget=$BUDGET T0=$t0_mode pobject=$pobject_mode)"
  local cmd=(
    timeout "$RUN_TIMEOUT" "$PYAB" "$PROBE"
    --workload "$workload" --task-indices "$TASK_INDICES" --budget "$BUDGET"
    --api-base "http://127.0.0.1:$PROXY_PORT/v1" --model "$MODEL_LABEL"
    --p-object-mode "$pobject_mode"
    --output-csv "$arm_dir/results.csv" --events-jsonl "$arm_dir/results.events.jsonl"
    --experiment-run "$repeat"
  )
  # math-only env: the wolfram budget guard (both arms) + coalescing-off on the memoize arm
  # only (fixes a nested-memoize deadlock; NEVER set this for hotpotqa -- see the module
  # header, same runaway lesson as run_e10_width_sweep.sh).
  local extra_env=()
  if [ "$workload" = "math" ]; then
    extra_env+=("WOLFRAM_BUDGET_CAP=$WOLFRAM_CAP" "WOLFRAM_BUDGET_COUNTER=$WOLFRAM_COUNTER_DIR/counter.txt")
    [ "$pobject_mode" = "memoize" ] && extra_env+=("P_OBJECT_NO_SINGLEFLIGHT=1")
  fi
  ( cd "$AB" && env "${extra_env[@]}" "$PYAB" "$ENERGY_MON" \
      --out "$arm_dir/energy.csv" --samples-out "$arm_dir/energy_samples.csv" \
      --idle-seconds 3 --sample-interval 0.2 \
      -- "${cmd[@]}" \
  ) > "$arm_dir/run.log" 2>&1
  local status=$?
  stop_proxy

  # in-band guard: 0 proxy traffic means the proxy was bypassed -- fail honestly instead of
  # reporting a result that was never actually routed through it.
  local plines
  plines=$(wc -l < "$arm_dir/proxy_log.jsonl" 2>/dev/null || echo 0)
  if [ "${plines:-0}" -eq 0 ]; then
    echo "[abmcts][$workload][r$repeat][$label] WARN: proxy traffic 0 -- suspected bypass, treating as FAILED"
    status=97
  fi
  if [ $status -ne 0 ]; then
    echo "[abmcts][$workload][r$repeat][$label] FAILED status=$status -- tail:"; tail -15 "$arm_dir/run.log"
  else
    echo "[abmcts][$workload][r$repeat][$label] done (proxy_lines=$plines)"
  fi
  return $status
}

echo "[abmcts] workloads: $WORKLOADS / repeats=$REPEATS / task-indices=$TASK_INDICES / budget=$BUDGET / timeout=${RUN_TIMEOUT}s"

FAIL=0
for workload in $WORKLOADS; do
  for repeat in $(seq "${REP_START:-1}" "$REPEATS"); do
    run_arm "$workload" baseline off observe "$repeat" || FAIL=$((FAIL + 1))
    run_arm "$workload" joint on memoize "$repeat" || FAIL=$((FAIL + 1))
  done
done

cleanup; trap - EXIT
echo "[abmcts] fail_count=$FAIL"
echo "[abmcts] ALL DONE rc=$FAIL"
exit $FAIL
