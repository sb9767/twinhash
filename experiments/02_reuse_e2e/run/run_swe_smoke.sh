#!/bin/bash
# SWE-bench Lite tool-track: real-LLM smoke run. NOT executed as part of the CPU-only
# prep pass -- prepared/reviewed only. GPU execution (starting the SGLang server below)
# is a separate, explicit trigger -- not something this file runs on its own.
#
# Assumes SGLang serving Qwen/Qwen3-14B on :8010 (house convention) -- this script starts
# that server itself and tears it down on exit. NOT via
# third_party/AgentBench/scripts/start_official_backend.sh (the shared, read-only
# launcher the E9 scripts use): that script hardcodes `--context-length 8192`, tuned for
# AgentBench's short-context workloads (HotpotQA). SWE-bench observations can run up to
# 10,000 chars each (swebench.yaml's own observation_template) and accumulate over up to
# step_limit=250 turns -- 8192 tokens would hit litellm's ContextWindowExceededError
# (non-retryable, see minisweagent.models.litellm_model.LitellmModel.abort_exceptions)
# within a handful of turns, measuring "time to crash" instead of real per-instance
# timing. So this script replicates that launcher's B2_SGLang path directly (same
# pinned sglang source/commit, same serving interpreter, same model/port/mem-fraction
# conventions) with --context-length raised and --tool-call-parser/--reasoning-parser
# added (see below). This does not change GPU memory pressure: the KV-cache pool is
# sized by --mem-fraction-static / --max-total-tokens (unchanged), --context-length only
# raises the per-sequence cap within that already-budgeted pool.
#
# --tool-call-parser qwen25 (REQUIRED, not optional): without it, SGLang returns
# Qwen3's native `<tool_call>\n{"name":"bash",...}\n</tool_call>` text as plain
# message.content instead of the structured OpenAI message.tool_calls field that
# minisweagent.models.litellm_model.LitellmModel._parse_actions() reads -- so
# mini-swe-agent sees zero tool calls on every turn and raises FormatError repeatedly
# (RepeatedFormatError after 3, see AgentConfig.max_consecutive_format_errors). Root-
# caused from a real calibration run's captured raw response and confirmed by replaying
# that exact response through the installed
# sglang.srt.function_call.qwen25_detector.Qwen25Detector (registered under "qwen25" in
# ToolCallParserEnum, third_party/sglang/python/sglang/srt/function_call/
# function_call_parser.py -- its own docstring: "Detector for Qwen 2.5 and Qwen 3 model
# function call format", bot_token="<tool_call>\n" -- matches exactly). There is no
# separate "qwen3" tool-call-parser key in this pinned sglang commit; "qwen25" is correct
# for Qwen3-14B too.
# --reasoning-parser qwen3: separates the <think>...</think> block Qwen3 emits (thinking
# mode) into a distinct reasoning_content field instead of leaving it inline in content.
# Defense in depth alongside disabling thinking via chat_template_kwargs (see
# configs/swe_track.yaml) -- harmless no-op if thinking is off and no <think> tag appears.
#
# Safety rules (house safety rule):
#   - model size: Qwen3-14B only, never >14B -- MODEL=/SERVED_MODEL= below must not change.
#   - run this whole script under mem_guard, e.g. in a second terminal:
#       bash mem_guard.sh <this_script's_pid> 80 5
#     (kills the whole process group if available RAM drops below 80GB -- see
#     mem_guard.sh's own header. mem_guard is a manual/external wrapper, not invoked
#     inline here, matching how every other E9-family launcher documents it.)
#   - do not run concurrently with another GPU-serving script (OOM risk, house rule).
#
# Output: $RAW/swe_track/<RUN_LABEL>/trace.events.jsonl (shared across all instances, the
# "stem" loader convention used elsewhere in this project) + per-instance
# trajectories/<instance_id>.traj.json (mini-swe-agent's own format).
#
# Usage:
#   bash run_swe_smoke.sh                 # N_INSTANCES=10 (default), fresh run label
#   N_INSTANCES=20 bash run_swe_smoke.sh   # override instance count
#   RUN_LABEL=my_run bash run_swe_smoke.sh # override output subdir (default: timestamp)
#   INSTANCE_IDS="a__a-1 b__b-2" bash run_swe_smoke.sh   # explicit instances (skips
#                                                          select_instances.py; overrides N_INSTANCES)
#   WALL_TIME_LIMIT_S=1800 bash run_swe_smoke.sh          # per-instance wall-clock cap
#     (agent-level, graceful TimeExceeded exit -- still traces cleanly; default 1800s.
#     0 disables the cap, matching AgentConfig.wall_time_limit_seconds convention.)
#   SGLANG_CONTEXT_LEN=65536 bash run_swe_smoke.sh        # per-sequence context cap
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
THIRD_PARTY="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}"
# instrumented_agent.py/object_trace.py/select_instances.py/configs/swe_track.yaml and
# this track's own dedicated .venv live here (see src/integration/swe/setup_env.sh).
SWE_DIR="$ROOT/src/integration/swe"
VENV="$SWE_DIR/.venv"
SERVING_PY="${TWINHASH_SERVING_PYTHON:-python3}"
# The SGLang server runs in its own environment (envs/sglang_server.txt): set
# SGLANG_PYTHON to its interpreter, or SERVER_ENV to its conda env name.
if [[ -n "${SGLANG_PYTHON:-}" ]]; then
  SGLANG_CMD=("$SGLANG_PYTHON")
else
  SGLANG_CMD=(conda run --no-capture-output -n "${SERVER_ENV:-kvflow_sglang}" python)
fi
N_INSTANCES="${N_INSTANCES:-10}"
RUN_LABEL="${RUN_LABEL:-swe_lite_smoke_$(date +%Y%m%d_%H%M%S)}"
OUT="${TWINHASH_RAW:-$ROOT/results/raw}/swe_track/$RUN_LABEL"
SGLANG_PORT=8010
SGLANG_CONTEXT_LEN="${SGLANG_CONTEXT_LEN:-40960}"
SGLANG_MAX_TOTAL_TOKENS="${SGLANG_MAX_TOTAL_TOKENS:-131072}"
SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.75}"
WALL_TIME_LIMIT_S="${WALL_TIME_LIMIT_S:-1800}"
mkdir -p "$OUT/trajectories" "$OUT/server_logs"
echo $$ > "$OUT/run.pid"  # so an external `bash mem_guard.sh $(cat run.pid) 80 5` can find this script's PID
TIMING_CSV="$OUT/timing.csv"
echo "instance_id,image_precached,start_epoch,end_epoch,elapsed_s,exit_status" > "$TIMING_CSV"

# Keeps every mini-swe-agent artifact (module import path, global config dotfile dir)
# inside src/integration/swe/ + this run's own output dir -- this task's declared output
# scope.
export PYTHONPATH="$SWE_DIR:${PYTHONPATH:-}"
export MSWEA_GLOBAL_CONFIG_DIR="$SWE_DIR/.mswea_config"
export MSWEA_SILENT_STARTUP=1

if [ ! -x "$VENV/bin/mini-extra" ]; then
  echo "[swe_smoke] $VENV missing -- run setup_env.sh first" >&2
  exit 1
fi

# 1) SGLang server (Qwen3-14B, hard limit -- do not raise). Replicates
#    start_official_backend.sh's B2_SGLang path (same pinned sglang source/commit) with
#    only --context-length raised -- see header comment.
# kill_tree: identical to the one canonical across the E9 launchers (self-kill guard
# included).
# Measured: an older version (unconditional group-kill) combined with starting the
# server without setsid caused the EXIT trap to kill -9 its own group (this script plus
# its parent chain) too, so the chain never got to print the ALL DONE marker. The server
# below is started isolated via setsid.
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

SGLANG_SOURCE="$THIRD_PARTY/sglang/python"
SGLANG_EXPECTED_COMMIT="b0d25e72c401f37b55d689ddbf05b8c583afe854"
SGLANG_ACTUAL_COMMIT="$(git -C "$THIRD_PARTY/sglang" rev-parse HEAD 2>/dev/null)"
if [ "$SGLANG_ACTUAL_COMMIT" != "$SGLANG_EXPECTED_COMMIT" ]; then
  echo "[swe_smoke] sglang commit mismatch: expected $SGLANG_EXPECTED_COMMIT, found $SGLANG_ACTUAL_COMMIT" >&2
  exit 3
fi

PYTHONPATH="$SGLANG_SOURCE:${PYTHONPATH:-}" setsid "${SGLANG_CMD[@]}" \
  -m sglang.launch_server \
  --model-path Qwen/Qwen3-14B \
  --served-model-name qwen3-14b \
  --host 127.0.0.1 --port "$SGLANG_PORT" \
  --trust-remote-code \
  --context-length "$SGLANG_CONTEXT_LEN" \
  --tool-call-parser qwen25 \
  --reasoning-parser qwen3 \
  --enable-metrics \
  --mem-fraction-static "$SGLANG_MEM_FRACTION" \
  --max-total-tokens "$SGLANG_MAX_TOTAL_TOKENS" \
  > "$OUT/server_logs/sglang_server.log" 2>&1 &
SRV=$!
trap 'kill_tree "$SRV"; wait 2>/dev/null' EXIT

waited=0
until curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1; do
  kill -0 "$SRV" 2>/dev/null || { echo "[swe_smoke] sglang died during startup"; exit 1; }
  sleep 15; waited=$((waited + 15))
  [ $waited -ge 2400 ] && { echo "[swe_smoke] sglang startup timeout (${waited}s)"; exit 1; }
done
echo "[swe_smoke] sglang ready (${waited}s)"

# 2) Pick instance_ids: explicit INSTANCE_IDS env var wins, else first N sorted
#    (deterministic, cached HF dataset, offline).
if [ -n "${INSTANCE_IDS:-}" ]; then
  read -r -a INSTANCE_ID_LIST <<< "$INSTANCE_IDS"
else
  mapfile -t INSTANCE_ID_LIST < <("$VENV/bin/python" "$SWE_DIR/select_instances.py" "$N_INSTANCES")
fi
echo "[swe_smoke] running ${#INSTANCE_ID_LIST[@]} instances: ${INSTANCE_ID_LIST[*]}"

TRACE_PATH="$OUT/trace.events.jsonl"
OVERALL_STATUS=0
for instance_id in "${INSTANCE_ID_LIST[@]}"; do
  echo "[swe_smoke] === $instance_id ==="
  # NOTE: each instance pulls+starts its own per-instance SWE-bench docker image
  # (docker.io/swebench/sweb.eval.x86_64.<instance>:latest) -- first run per instance
  # pays a docker pull; see run report for size/risk notes. Sequential on purpose
  # (ObjectTraceWriter is process-local-lock-safe, not cross-process-safe -- see
  # object_trace.py docstring).
  image_name=$(python3 -c "print('docker.io/swebench/sweb.eval.x86_64.${instance_id}'.replace('__','_1776_').lower() + ':latest')")
  precached="no"
  docker image inspect "$image_name" >/dev/null 2>&1 && precached="yes"

  t0=$(date +%s)
  "$VENV/bin/mini-extra" swebench-single \
    --subset lite --split test -i "$instance_id" \
    -c swebench.yaml -c "$SWE_DIR/configs/swe_track.yaml" \
    -c "agent.trace_path=$TRACE_PATH" \
    -c "agent.trace_agent_key=minisweagent_${instance_id}" \
    -c "agent.wall_time_limit_seconds=$WALL_TIME_LIMIT_S" \
    -o "$OUT/trajectories/${instance_id}.traj.json" \
    > "$OUT/trajectories/${instance_id}.log" 2>&1
  status=$?
  t1=$(date +%s)
  exit_status=$(python3 -c "
import json
try:
    print(json.load(open('$OUT/trajectories/${instance_id}.traj.json')).get('info', {}).get('exit_status', 'UNKNOWN'))
except Exception:
    print('NO_TRAJ_FILE')
" 2>/dev/null)
  echo "${instance_id},${precached},${t0},${t1},$((t1 - t0)),${exit_status}" >> "$TIMING_CSV"
  echo "[swe_smoke][$instance_id] elapsed=$((t1 - t0))s precached_image=${precached} exit_status=${exit_status} process_status=${status}"
  [ $status -eq 0 ] || { echo "[swe_smoke][$instance_id] FAILED status=$status -- tail:"; tail -40 "$OUT/trajectories/${instance_id}.log"; OVERALL_STATUS=1; }
done

kill_tree "$SRV"
wait 2>/dev/null
echo "[swe_smoke] ALL DONE -- trace: $TRACE_PATH"
exit $OVERALL_STATUS
