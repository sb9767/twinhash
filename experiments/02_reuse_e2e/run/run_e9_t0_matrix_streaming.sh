#!/bin/bash
# E9 matrix (streaming-caching remeasurement variant): a copy of run_e9_t0_matrix.sh.
# After streaming (stream:true) caching was added to response_proxy.py, this dedicated
# runner remeasures the decode-reuse cells that had been "0" the whole time for the
# streaming agents (ReAct/LLMCompiler). The original run_e9_t0_matrix.sh (and its output,
# $RAW/e9_t0_matrix/, the old "streaming not cached" measurement) stays frozen for
# comparison -- this script never touches it and only writes to its own separate OUT.
#
# Differences from the original:
#   1) OUT/CONFIG can be overridden via env (the original hardcodes them) -- lets the
#      campaign's real run and its smoke run reuse the same script with different
#      OUT/CONFIG.
#   2) llmcompiler_math is no longer excluded from the CELLS listing -- the original
#      hardcoded a skip for it because it "wasn't in the config," but
#      AgentBench-LLMCompiler actually does support the math workload, already confirmed
#      under $RAW/llmcompiler_math_cell/ (an earlier P_Object_observe-axis run, rc=0,
#      completed 10/10 samples), and that llmcompiler_math config block has since been
#      added to CONFIG (qwen3_14b_e9_proxy.yaml) too.
#   3) the log tag is changed to [e9-matrix-streaming] to distinguish it from the
#      original campaign's log.
#   4) everything else (the real-completions readiness probe, kill_tree, "proxy restart =
#      cache reset," the run_arm structure, the safety rules) is identical to the
#      original -- already patched there.
#
# Runs every cell's baseline(T0_CACHE=off)/cache(on) x REPEAT 2 fully sequentially.
# No concurrent execution (OOM risk) -- one shared SGLang 14B :8010 server for every cell,
# and between arms only flush_cache + a proxy restart (= cache reset) happens.
# If any webshop cell is included, also starts WebShop Flask :3000 -- if that fails, only
# the webshop cells are skipped and everything else continues (same policy as
# run_unified_matrix_campaign.sh).
# Safety rule: Qwen3-14B and under only, run this under mem_guard
#   (mem_guard.sh <pid> 80 5, applied from outside this script).
# Output: $OUT/<cell>/{baseline,cache}_r{1,2}/ (default OUT=e9_t0_matrix_streaming).
# Completion must be judged by the "[e9-matrix-streaming] ALL DONE" marker in the log --
# pgrep has a self-matching trap, so never use it as a completion signal.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
AB="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/AgentBench"
WS="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/WebShop"
# AgentBench interpreter: the venv from envs/agentbench.txt. Set AGENTBENCH_PYTHON
# if it is not at third_party/AgentBench/.venv. The probes import this repo's
# src/oit package, so src goes on PYTHONPATH.
PYAB="${AGENTBENCH_PYTHON:-$AB/.venv/bin/python}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PROXY="$ROOT/src/oit/response_proxy.py"
CONFIG="${CONFIG:-$HERE/qwen3_14b_e9_proxy.yaml}"
ENERGY_MON="$HERE/run_with_gpu_cpu_energy_monitor.py"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
OUT="${OUT:-$RAW/e9_t0_matrix_streaming}"
SGLANG_PORT=8010
PROXY_PORT=8020
REPEATS="${REPEATS:-2}"
RUN_TIMEOUT="${RUN_TIMEOUT:-3600}"
RUN_WEBSHOP="${RUN_WEBSHOP:-1}"
WEBSHOP_PYTHON="${WEBSHOP_PYTHON:-python3}"
DRY_RUN="${DRY_RUN:-0}"
mkdir -p "$OUT"

AGENTS="react reflexion lats llmcompiler"
WORKLOADS="hotpotqa webshop math humaneval"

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
# itself too -- it dies silently without ever printing the ALL DONE marker (the data
# survives, but completion can no longer be determined). So:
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
  # own group is what lets kill_tree kill only the server's group without touching the
  # orchestrator (see explanation above).
  setsid env MODEL=Qwen/Qwen3-14B SERVED_MODEL=qwen3-14b PORT=$SGLANG_PORT MEM_FRACTION=0.75 \
    bash "$AB/scripts/start_official_backend.sh" B2_SGLang \
    > "$OUT/sglang_server.log" 2>&1 &
  SRV=$!
fi

PROXY_PID=""
WSRV=""
cleanup() {
  [ -n "$PROXY_PID" ] && kill -9 "$PROXY_PID" 2>/dev/null
  [ -n "$WSRV" ] && kill_tree "$WSRV"
  [ -n "$SRV" ] && kill_tree "$SRV"
  wait 2>/dev/null
}
trap cleanup EXIT

if [[ "$DRY_RUN" != "1" ]]; then
  # Readiness is judged by "a real 1-token completions call succeeding," not flush_cache
  # (measured lesson, patched identically in run_e9_t0_matrix.sh: SGLang's HTTP server
  # already returns 200 on flush_cache before the model finishes loading, and hitting
  # flush while still half-initialized can crash radix_cache with a dec_lock_ref NoneType).
  waited=0
  until curl -fsS -m 30 "http://127.0.0.1:$SGLANG_PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"qwen3-14b","messages":[{"role":"user","content":"ping"}],"max_tokens":1}' >/dev/null 2>&1; do
    kill -0 "$SRV" 2>/dev/null || { echo "[e9-matrix-streaming] sglang died during startup"; exit 1; }
    sleep 15; waited=$((waited + 15))
    [ $waited -ge 2400 ] && { echo "[e9-matrix-streaming] sglang startup timeout (${waited}s)"; exit 1; }
  done
  echo "[e9-matrix-streaming] sglang REAL-ready (${waited}s)"
fi

# WebShop Flask (:3000, CPU) -- if it fails, only the webshop cells are skipped,
# everything else continues. Started via setsid into its own group for the same reason
# as SGLang (keeps kill_tree from killing itself).
WEBSHOP_OK=0
if [[ "$RUN_WEBSHOP" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY RUN: webshop $WEBSHOP_PYTHON -m web_agent_site.app"
    WEBSHOP_OK=1
  else
    setsid bash -c "cd '$WS' && exec '$WEBSHOP_PYTHON' -m web_agent_site.app" \
      > "$OUT/webshop_server.log" 2>&1 &
    WSRV=$!
    waited=0
    until curl -fsS http://127.0.0.1:3000/ >/dev/null 2>&1; do
      kill -0 "$WSRV" 2>/dev/null || { echo "[e9-matrix-streaming] webshop died (continuing, webshop cells excluded)"; break; }
      sleep 10; waited=$((waited + 10))
      [ $waited -ge 600 ] && { echo "[e9-matrix-streaming] webshop timeout (continuing, webshop cells excluded)"; break; }
    done
    curl -fsS http://127.0.0.1:3000/ >/dev/null 2>&1 && { WEBSHOP_OK=1; echo "[e9-matrix-streaming] webshop ready (${waited}s)"; }
  fi
fi

# Starts/stops the caching proxy. Its mode is fixed by env (T0_CACHE) at process start, so
# switching arms means restarting the proxy, and that restart doubles as "clear the cache."
#
# Caution (measured bug #2 -- "the cache arm bypassed the proxy"): across the matrix's 15
# cells x 60 runs, only the very first arm (react_hotpotqa baseline_r1) ever showed real
# traffic in proxy_log.jsonl, and that log's timestamps spanned from the start to 11h45m
# later (when the whole matrix finished) -- i.e. that first proxy process never died and
# kept serving every later cell's traffic (in off mode!) the whole time. The cause looks
# like stop_proxy()'s plain kill (SIGTERM) failing to reliably kill the proxy under some
# condition (the exact kernel/thread-level mechanism was never pinned down); the next
# start_proxy() would then launch a "new" proxy that actually failed to bind the port, but
# its healthcheck curl got answered first by the still-alive "old" proxy and was mistaken
# for success -- so every arm after that was silently routed through the old (off-mode)
# proxy instead. Two layers of defense:
#   1) stop_proxy: SIGKILL instead of SIGTERM -- the kernel kills it immediately and
#      unconditionally (can't be caught or ignored).
#   2) start_proxy: a successful healthcheck only proves "someone answered," not "the PID I
#      just started," so it checks via ss which PID is actually bound to :$PROXY_PORT and
#      verifies it matches PROXY_PID. On a mismatch (meaning the old proxy is still alive),
#      it force-kills that PID and returns failure, honestly recording that arm as FAILED
#      (better than silently producing wrong data) -- the next arm's start_proxy() retries.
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
    kill -0 "$PROXY_PID" 2>/dev/null || { echo "[e9-matrix-streaming] proxy(mode=$mode) died on startup"; return 1; }
    sleep 1; waited=$((waited + 1))
    [ $waited -ge 60 ] && { echo "[e9-matrix-streaming] proxy(mode=$mode) startup timeout"; return 1; }
  done
  local bound_pid
  bound_pid=$(ss -ltnp 2>/dev/null | grep ":$PROXY_PORT " | grep -oP 'pid=\K[0-9]+' | head -1)
  if [ -n "$bound_pid" ] && [ "$bound_pid" != "$PROXY_PID" ]; then
    echo "[e9-matrix-streaming] proxy PORT MISMATCH: started pid=$PROXY_PID but :$PROXY_PORT is actually held by pid=$bound_pid -- the old proxy never died. Killing it and failing this arm" >&2
    kill -9 "$bound_pid" 2>/dev/null
    kill -9 "$PROXY_PID" 2>/dev/null
    PROXY_PID=""
    return 1
  fi
  kill -0 "$PROXY_PID" 2>/dev/null || { echo "[e9-matrix-streaming] proxy(mode=$mode) died right after healthcheck (race)"; return 1; }
}

stop_proxy() {
  if [ -n "$PROXY_PID" ]; then
    kill -9 "$PROXY_PID" 2>/dev/null
    wait "$PROXY_PID" 2>/dev/null
  fi
  PROXY_PID=""
}

# One cell = agent_workload (e.g. lats_hotpotqa). Runs REPEATS x {baseline,cache} sequentially.
run_arm() {
  local cell=$1 label=$2 mode=$3 repeat=$4
  local arm_dir="$OUT/$cell/${label}_r${repeat}"
  local agent_key="$cell"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY RUN: [$cell][r$repeat][$label] T0_CACHE=$mode -> $arm_dir"
    return 0
  fi

  mkdir -p "$arm_dir"
  curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1 \
    || echo "[e9-matrix-streaming][$cell][r$repeat][$label] sglang flush_cache failed (continuing)"
  start_proxy "$mode" "$arm_dir/proxy_log.jsonl" || return 1

  echo "[e9-matrix-streaming][$cell][r$repeat][$label] starting (T0_CACHE=$mode)"
  local cmd=(
    timeout "$RUN_TIMEOUT" "$PYAB" scripts/agentbench_probe.py
    --agent "$agent_key" --config "$CONFIG"
    --output-csv "$arm_dir/results.csv"
    --backend-label "T0_${label}"
    --model-label qwen3-14b --samples-label n10
    --experiment-run "$repeat"
    --p-object-mode off --canonical-prefix-mode off
  )
  ( cd "$AB" && "$PYAB" "$ENERGY_MON" \
      --out "$arm_dir/energy.csv" --samples-out "$arm_dir/energy_samples.csv" \
      --idle-seconds 3 --sample-interval 0.2 \
      -- "${cmd[@]}" \
  ) > "$arm_dir/run.log" 2>&1
  local status=$?

  stop_proxy
  if [ $status -ne 0 ]; then
    echo "[e9-matrix-streaming][$cell][r$repeat][$label] FAILED status=$status -- tail:"
    tail -25 "$arm_dir/run.log"
  else
    echo "[e9-matrix-streaming][$cell][r$repeat][$label] done"
  fi
  return $status
}

# Lists only the cells that actually exist (webshop only when WEBSHOP_OK). Unlike the
# original, llmcompiler x math is no longer hardcoded-skipped -- a llmcompiler_math block
# has been added to CONFIG (qwen3_14b_e9_proxy.yaml), and AgentBench-LLMCompiler actually
# supporting the math workload was already confirmed under $RAW/llmcompiler_math_cell/
# (get_tools(workload='math') correctly provides wolframalpha/simplecalc/finish, and an
# earlier P_Object_observe-axis run completed rc=0 with 10/10 samples). Even so, if a
# custom CONFIG is passed (e.g. an older one) without that block, agentbench_probe.py will
# honestly fail just that one arm on the missing agent key -- it won't block the whole
# matrix.
# Passing ONLY_CELLS (space-separated) narrows to that subset, and ONLY_ARMS
# ("baseline"/"cache"/"baseline cache") narrows the arms too -- e.g. on a rerun, reuse
# baseline and only redo cache.
CELLS=""
for agent in $AGENTS; do
  for workload in $WORKLOADS; do
    if [[ "$workload" == "webshop" && "$WEBSHOP_OK" != "1" ]]; then
      continue
    fi
    CELLS="$CELLS ${agent}_${workload}"
  done
done
if [[ -n "${ONLY_CELLS:-}" ]]; then
  filtered=""
  for cell in $ONLY_CELLS; do
    case " $CELLS " in
      *" $cell "*) filtered="$filtered $cell" ;;
      *) echo "[e9-matrix-streaming] ONLY_CELLS: '$cell' not a valid cell, skipping" ;;
    esac
  done
  CELLS="$filtered"
fi
ONLY_ARMS="${ONLY_ARMS:-baseline cache}"
echo "[e9-matrix-streaming] OUT=$OUT CONFIG=$CONFIG"
echo "[e9-matrix-streaming] cells ($(echo $CELLS | wc -w)): $CELLS"
echo "[e9-matrix-streaming] arms: $ONLY_ARMS, repeats: $REPEATS"

FAIL_COUNT=0
for cell in $CELLS; do
  for repeat in $(seq 1 "$REPEATS"); do
    for arm in $ONLY_ARMS; do
      case "$arm" in
        baseline) run_arm "$cell" baseline off "$repeat" || FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
        cache) run_arm "$cell" cache on "$repeat" || FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
        *) echo "[e9-matrix-streaming] unknown arm '$arm' (expected baseline|cache)"; FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
      esac
    done
  done
done

if [[ "$DRY_RUN" != "1" ]]; then
  kill_tree "$SRV"
  [ -n "$WSRV" ] && kill_tree "$WSRV"
fi
wait 2>/dev/null
echo "[e9-matrix-streaming] fail_count=$FAIL_COUNT"
echo "[e9-matrix-streaming] ALL DONE"
[ "$FAIL_COUNT" -eq 0 ]
