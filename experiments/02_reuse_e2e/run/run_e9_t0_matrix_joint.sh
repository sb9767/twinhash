#!/bin/bash
# E9 joint campaign (trimmed): T3 (P-Object memoize) + T0 (response cache) both ON.
# Instead of the full 15 cells x 2 arms, runs only a justified subset -- the rest is cut
# because it would just waste time:
#
#   (1) all 4 webshop cells excluded. oit/tool_registry.py's safe_tools() gives
#       SAFE_TOOLS["webshop"] = set() (confirmed in the actual code) -- there is not a
#       single tool in webshop that P-Object can memoize. So T3 is structurally a no-op on
#       webshop, and T0 was also reported to have no duplicate calls on the webshop
#       workload (m2 prompt-dup). So running t3only/joint on webshop would just be
#       re-measuring baseline.
#
#   (2) t3only (REPEAT 2) targets only 8 cells: react_hotpotqa, react_math,
#       reflexion_hotpotqa, reflexion_math, reflexion_humaneval, lats_humaneval,
#       llmcompiler_hotpotqa, llmcompiler_humaneval.
#       lats_hotpotqa/react_humaneval/lats_math are left out -- real T3 observe/memoize A/B
#       results for them already exist under
#       $RAW/unified_energy_pairs/<cell>/{observe,memoize}/ (confirmed: all three cells
#       have a memoize/results.csv with status=ok) -- rerunning them would be a duplicate.
#
#   (3) joint (REPEAT 2) targets only 3 cells: lats_hotpotqa, lats_humaneval, lats_math.
#       For T0 to have anything to save, there has to be duplicate LLM calls to begin with,
#       and that pattern only comes from LATS's n_generate_sample=5 fan-out (calling the
#       same messages 5 times concurrently) -- react/reflexion/llmcompiler have no such
#       multi-sample-per-step structure (the evidence: lats_* are the only cells with
#       m2 prompt-dup>0). Every other cell would have joint approximately equal to t3only,
#       so it's skipped -- once the matrix (run_e9_t0_matrix.sh) is done, if measurement
#       turns up more cells with hit>0, add them then (update the hardcoded list in this
#       script).
#       lats_humaneval is in both (2) and (3), so it runs both t3only and joint.
#
#   REPEAT=2 throughout, 8x2 (t3only) + 3x2 (joint) = 22 runs total.
#
# Never uses webshop at all, so there is no WebShop-Flask-startup code here (kept simple).
#
# Must confirm before running: this script uses the GPU -- "no concurrent execution" with
# run_e9_t0_matrix.sh (or any other GPU job) applies here too (OOM risk, house rule). Check
# that SGLang :8010 is free and nvidia-smi is clear before starting -- this script itself
# has no logic to wait for another job to finish (intentional: a wait-then-auto-start chain
# should be triggered explicitly, under separately verifiable conditions).
#
# SMOKE_CELL=<cell> runs only that cell's arms with REPEATS=1, as a pre-flight check --
# to actually confirm both that P-Object is serving tools (results.csv's
# p_object_hits/p_object_reused_calls > 0) and that the proxy is serving the LLM
# (proxy_log.jsonl's hit > 0), pick a cell that has a joint arm (lats_hotpotqa/
# lats_humaneval/lats_math).
#
# Safety rule: Qwen3-14B and under only, run this under mem_guard
#   (mem_guard.sh <pid> 80 5, applied from outside this script).
# Output: $RAW/e9_t0_matrix/<cell>/{t3only,joint}_r{1,2}/ only.
# Completion must be judged by the "[e9-joint] ALL DONE" marker in the log (watch out for
# pgrep's self-matching trap).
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
CONFIG="$HERE/qwen3_14b_e9_proxy.yaml"
ENERGY_MON="$HERE/run_with_gpu_cpu_energy_monitor.py"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
OUT="$RAW/e9_t0_matrix"
SGLANG_PORT=8010
PROXY_PORT=8020
REPEATS="${REPEATS:-2}"
RUN_TIMEOUT="${RUN_TIMEOUT:-3600}"
SMOKE_CELL="${SMOKE_CELL:-}"
DRY_RUN="${DRY_RUN:-0}"
mkdir -p "$OUT"

# (2) the 8 cells that only run t3only -- excludes lats_hotpotqa/react_humaneval/lats_math,
#     which already have T3 A/B results in unified_energy_pairs.
T3ONLY_CELLS="react_hotpotqa react_math reflexion_hotpotqa reflexion_math reflexion_humaneval lats_humaneval llmcompiler_hotpotqa llmcompiler_humaneval"
# (3) the 3 cells that only run joint -- only the lats_* cells have a T0 duplicate-call
#     opportunity (m2 prompt-dup>0).
JOINT_CELLS="lats_hotpotqa lats_humaneval lats_math"

# start_official_backend.sh -> conda run -> sglang.launch_server forks off a number of
# compile_worker/scheduler/detokenizer child processes. setproctitle renames them so
# name-matching (pkill -f) can't catch them, and a plain `kill $PID` (SIGTERM, hits only
# one process) doesn't propagate, so they're orphaned still holding GPU memory (measured on
# the first E9 attempt: 51GB VRAM orphaned for hours). Kills the whole PGID, same as
# mem_guard.sh.
#
# Caution (measured bug): this orchestrator itself is started via setsid, so the
# orchestrator is its own process-group leader. If the server were simply started with
# `CMD &`, the server (and its children) would join the "same" group as the orchestrator,
# and when kill_tree sends kill -9 to that whole group, it would kill the orchestrator
# itself too -- it dies silently without ever printing the ALL DONE marker. So:
#   1) the server is always started via setsid into a "new" group (below) -- this is the
#      actual fix.
#   2) kill_tree still defends itself: if the PGID of the thing it's about to kill equals
#      the caller's own PGID (isolation broken), it refuses the group-kill and kills only
#      that single PID.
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

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY RUN: sglang MODEL=Qwen/Qwen3-14B SERVED_MODEL=qwen3-14b PORT=$SGLANG_PORT MEM_FRACTION=0.75"
  SRV=""
else
  # Starts via setsid into a new session/group -- separating it from this orchestrator's
  # own group (see explanation above).
  setsid env MODEL=Qwen/Qwen3-14B SERVED_MODEL=qwen3-14b PORT=$SGLANG_PORT MEM_FRACTION=0.75 \
    bash "$AB/scripts/start_official_backend.sh" B2_SGLang \
    > "$OUT/sglang_server_joint.log" 2>&1 &
  SRV=$!
fi

PROXY_PID=""
cleanup() {
  [ -n "$PROXY_PID" ] && kill -9 "$PROXY_PID" 2>/dev/null
  [ -n "$SRV" ] && kill_tree "$SRV"
  wait 2>/dev/null
}
trap cleanup EXIT

if [[ "$DRY_RUN" != "1" ]]; then
  waited=0
  until curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1; do
    kill -0 "$SRV" 2>/dev/null || { echo "[e9-joint] sglang died during startup"; exit 1; }
    sleep 15; waited=$((waited + 15))
    [ $waited -ge 2400 ] && { echo "[e9-joint] sglang startup timeout (${waited}s)"; exit 1; }
  done
  echo "[e9-joint] sglang ready (${waited}s)"
fi

# Starts/stops the caching proxy. T0_CACHE is fixed by env at process start, so switching
# arms means restarting the proxy, and that restart doubles as "clear the cache."
#
# Caution (measured bug #2 -- "the cache/joint arm bypassed the proxy"): across the matrix
# (run_e9_t0_matrix.sh)'s 60 runs, only the very first arm ever showed real proxy traffic,
# and that proxy never died, going on to keep serving every later cell (in its original
# mode) the whole time -- the cause looks like stop_proxy()'s plain kill (SIGTERM) failing
# to reliably kill it. Two layers of defense:
#   1) stop_proxy: SIGKILL -- the kernel kills it immediately and unconditionally.
#   2) start_proxy: after a successful healthcheck, verifies via ss that the PID actually
#      bound to :$PROXY_PORT matches PROXY_PID -- a mismatch means the old proxy is still
#      alive, so it force-kills that PID and honestly returns failure for this arm (the
#      next arm's start_proxy() retries).
start_proxy() {
  local mode=$1 log=$2
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY RUN: T0_CACHE=$mode proxy -> log=$log"
    return 0
  fi
  T0_CACHE="$mode" T0_LISTEN_HOST=127.0.0.1 T0_LISTEN_PORT=$PROXY_PORT \
    T0_UPSTREAM_BASE="http://127.0.0.1:$SGLANG_PORT" T0_LOG_PATH="$log" \
    "$PYAB" "$PROXY" > "$OUT/proxy_current.log" 2>&1 &
  PROXY_PID=$!
  local waited=0
  until curl -fsS "http://127.0.0.1:$PROXY_PORT/__t0_health" >/dev/null 2>&1; do
    kill -0 "$PROXY_PID" 2>/dev/null || { echo "[e9-joint] proxy(mode=$mode) died on startup"; return 1; }
    sleep 1; waited=$((waited + 1))
    [ $waited -ge 60 ] && { echo "[e9-joint] proxy(mode=$mode) startup timeout"; return 1; }
  done
  local bound_pid
  bound_pid=$(ss -ltnp 2>/dev/null | grep ":$PROXY_PORT " | grep -oP 'pid=\K[0-9]+' | head -1)
  if [ -n "$bound_pid" ] && [ "$bound_pid" != "$PROXY_PID" ]; then
    echo "[e9-joint] proxy PORT MISMATCH: started pid=$PROXY_PID but :$PROXY_PORT is actually held by pid=$bound_pid -- the old proxy never died. Killing it and failing this arm" >&2
    kill -9 "$bound_pid" 2>/dev/null
    kill -9 "$PROXY_PID" 2>/dev/null
    PROXY_PID=""
    return 1
  fi
  kill -0 "$PROXY_PID" 2>/dev/null || { echo "[e9-joint] proxy(mode=$mode) died right after healthcheck (race)"; return 1; }
}

stop_proxy() {
  if [ -n "$PROXY_PID" ]; then
    kill -9 "$PROXY_PID" 2>/dev/null
    wait "$PROXY_PID" 2>/dev/null
  fi
  PROXY_PID=""
}

# One cell = agent_workload (e.g. lats_hotpotqa).
# label=t3only  -> T0_CACHE=off (the proxy just passes through) + --p-object-mode memoize
# label=joint   -> T0_CACHE=on                                 + --p-object-mode memoize
run_arm() {
  local cell=$1 label=$2 t0_mode=$3 pobject_mode=$4 repeat=$5
  local arm_dir="$OUT/$cell/${label}_r${repeat}"
  local agent_key="$cell"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY RUN: [$cell][r$repeat][$label] T0_CACHE=$t0_mode p-object-mode=$pobject_mode -> $arm_dir"
    return 0
  fi

  mkdir -p "$arm_dir"
  curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1 \
    || echo "[e9-joint][$cell][r$repeat][$label] sglang flush_cache failed (continuing)"
  start_proxy "$t0_mode" "$arm_dir/proxy_log.jsonl" || return 1

  echo "[e9-joint][$cell][r$repeat][$label] starting (T0_CACHE=$t0_mode, p-object-mode=$pobject_mode)"
  local cmd=(
    timeout "$RUN_TIMEOUT" "$PYAB" scripts/agentbench_probe.py
    --agent "$agent_key" --config "$CONFIG"
    --output-csv "$arm_dir/results.csv"
    --backend-label "T3T0_${label}"
    --model-label qwen3-14b --samples-label n10
    --experiment-run "$repeat"
    --p-object-mode "$pobject_mode" --canonical-prefix-mode off
  )
  ( cd "$AB" && "$PYAB" "$ENERGY_MON" \
      --out "$arm_dir/energy.csv" --samples-out "$arm_dir/energy_samples.csv" \
      --idle-seconds 3 --sample-interval 0.2 \
      -- "${cmd[@]}" \
  ) > "$arm_dir/run.log" 2>&1
  local status=$?

  stop_proxy
  if [ $status -ne 0 ]; then
    echo "[e9-joint][$cell][r$repeat][$label] FAILED status=$status -- tail:"
    tail -25 "$arm_dir/run.log"
  else
    echo "[e9-joint][$cell][r$repeat][$label] done"
  fi
  return $status
}

contains() {  # contains "<space separated list>" needle
  case " $1 " in *" $2 "*) return 0 ;; *) return 1 ;; esac
}

# ONLY_T3ONLY_CELLS/ONLY_JOINT_CELLS can narrow the target cells (same convention as
# run_e9_t0_matrix.sh's ONLY_CELLS) -- e.g. reuse the 16 t3only runs that already
# succeeded and only retry the 2 joint cells that timed out. Setting an empty string ("")
# explicitly skips that group entirely.
RUN_T3ONLY_CELLS="${ONLY_T3ONLY_CELLS-$T3ONLY_CELLS}"
RUN_JOINT_CELLS="${ONLY_JOINT_CELLS-$JOINT_CELLS}"
if [[ -n "$SMOKE_CELL" ]]; then
  RUN_T3ONLY_CELLS=""
  RUN_JOINT_CELLS=""
  contains "$T3ONLY_CELLS" "$SMOKE_CELL" && RUN_T3ONLY_CELLS="$SMOKE_CELL"
  contains "$JOINT_CELLS" "$SMOKE_CELL" && RUN_JOINT_CELLS="$SMOKE_CELL"
  if [[ -z "$RUN_T3ONLY_CELLS" && -z "$RUN_JOINT_CELLS" ]]; then
    echo "[e9-joint] SMOKE_CELL='$SMOKE_CELL' not in T3ONLY_CELLS or JOINT_CELLS, aborting"
    exit 2
  fi
  REPEATS=1
  echo "[e9-joint] SMOKE MODE: cell=$SMOKE_CELL repeats=1 t3only=[$RUN_T3ONLY_CELLS] joint=[$RUN_JOINT_CELLS]"
fi
echo "[e9-joint] t3only cells ($(echo $RUN_T3ONLY_CELLS | wc -w)): $RUN_T3ONLY_CELLS"
echo "[e9-joint] joint cells ($(echo $RUN_JOINT_CELLS | wc -w)): $RUN_JOINT_CELLS"

FAIL_COUNT=0
for cell in $RUN_T3ONLY_CELLS; do
  for repeat in $(seq 1 "$REPEATS"); do
    run_arm "$cell" t3only off memoize "$repeat" || FAIL_COUNT=$((FAIL_COUNT + 1))
  done
done
for cell in $RUN_JOINT_CELLS; do
  for repeat in $(seq 1 "$REPEATS"); do
    run_arm "$cell" joint on memoize "$repeat" || FAIL_COUNT=$((FAIL_COUNT + 1))
  done
done

if [[ "$DRY_RUN" != "1" ]]; then
  kill_tree "$SRV"
fi
wait 2>/dev/null
echo "[e9-joint] fail_count=$FAIL_COUNT"
echo "[e9-joint] ALL DONE"
[ "$FAIL_COUNT" -eq 0 ]
