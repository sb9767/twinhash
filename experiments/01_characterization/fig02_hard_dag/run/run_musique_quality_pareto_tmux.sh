#!/usr/bin/env bash
# LIVE launcher: starts a vLLM server and loads a model. PY must point at an
# interpreter with vLLM installed (SERVING_PYTHON in common/paths.py terms); CONDA_BIN its
# containing directory.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/01_characterization/fig02_hard_dag/run -> .../fig02_hard_dag -> .../01_characterization -> experiments -> repo root
ROOT="$(cd "$HERE/../../../.." && pwd)"
PY="${PY:?set PY to an interpreter with vllm installed}"
CONDA_BIN="${CONDA_BIN:?set CONDA_BIN to that interpreter bin directory}"
SESSION="${SESSION:-musique_quality_pareto}"
LOG_DIR="${TWINHASH_RAW:-$ROOT/results/raw}/fig02_hard_dag_quality_pareto/musique"
LOG="$LOG_DIR/${SESSION}.log"
PORT="${PORT:-18010}"
API_BASE="${API_BASE:-http://127.0.0.1:${PORT}/v1}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
MODEL_TAG="${MODEL_TAG:-$(echo "$MODEL_ID" | sed 's#[^A-Za-z0-9_]#_#g')}"
SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL_ID" | tr '[:upper:]' '[:lower:]' | tr '.-' '__')}"
LIMIT="${LIMIT:-32}"
OFFSET="${OFFSET:-0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.58}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:---enforce-eager}"
MAX_TOKENS="${MAX_TOKENS:-64}"

SCRIPT_DIR="$HERE"
cd "$ROOT"
mkdir -p "$LOG_DIR"

cmd=$(
  cat <<EOF
set -euo pipefail
cd '$ROOT'
SCRIPT_DIR='$SCRIPT_DIR'
PY='$PY'
CONDA_BIN='$CONDA_BIN'
LOG='$LOG'
LOG_DIR='$LOG_DIR'
PORT='$PORT'
API_BASE='$API_BASE'
MODEL_ID='$MODEL_ID'
MODEL_TAG='$MODEL_TAG'
SERVED_NAME='$SERVED_NAME'
LIMIT='$LIMIT'
OFFSET='$OFFSET'
MAX_MODEL_LEN='$MAX_MODEL_LEN'
GPU_MEMORY_UTILIZATION='$GPU_MEMORY_UTILIZATION'
VLLM_EXTRA_ARGS='$VLLM_EXTRA_ARGS'
MAX_TOKENS='$MAX_TOKENS'

: > "\$LOG"
log() { echo "\$*" | tee -a "\$LOG"; }
wait_for_server() {
  local url="\$1/models"
  local pid="\${2:-}"
  local timeout_sec="\${VLLM_START_TIMEOUT:-900}"
  local start
  start="\$(date +%s)"
  until curl -fsS "\$url" >/dev/null; do
    if [[ -n "\$pid" ]] && ! kill -0 "\$pid" 2>/dev/null; then
      log "[vllm] ERROR: server exited before ready"
      return 1
    fi
    if (( \$(date +%s) - start > timeout_sec )); then
      log "[vllm] ERROR: server did not become ready"
      return 1
    fi
    sleep 5
  done
}
stop_server() {
  local pid="\${1:-}"
  if [[ -n "\$pid" ]] && kill -0 "\$pid" 2>/dev/null; then
    kill "\$pid" || true
    wait "\$pid" || true
  fi
}

export PYTORCH_CUDA_ALLOC_CONF="\${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="\${TOKENIZERS_PARALLELISM:-false}"

log "[start] \$(date -Is)"
"\$PY" -m py_compile "\$SCRIPT_DIR/run_musique_quality_pareto.py"

read -r -a vllm_extra_args <<< "\$VLLM_EXTRA_ARGS"
env -u VLLM_EXTRA_ARGS -u VLLM_START_TIMEOUT PATH="\$CONDA_BIN:\$PATH" CUDA_VISIBLE_DEVICES="\${CUDA_VISIBLE_DEVICES:-0}" "\$PY" \\
  -m vllm.entrypoints.openai.api_server \\
  --model "\$MODEL_ID" \\
  --served-model-name "\$SERVED_NAME" \\
  --host 127.0.0.1 \\
  --port "\$PORT" \\
  --dtype bfloat16 \\
  --max-model-len "\$MAX_MODEL_LEN" \\
  --gpu-memory-utilization "\$GPU_MEMORY_UTILIZATION" \\
  --default-chat-template-kwargs '{"enable_thinking":false}' \\
  --trust-remote-code \\
  "\${vllm_extra_args[@]}" \\
  > "\$LOG_DIR/\${MODEL_TAG}_vllm.log" 2>&1 &
vllm_pid=\$!
trap 'stop_server "\${vllm_pid:-}"' EXIT
wait_for_server "\$API_BASE" "\$vllm_pid"
log "[vllm] ready \$MODEL_ID served=\$SERVED_NAME"

"\$PY" "\$SCRIPT_DIR/run_musique_quality_pareto.py" \\
  --api-base "\$API_BASE" \\
  --model-name "\$SERVED_NAME" \\
  --model-tag "\$MODEL_TAG" \\
  --limit "\$LIMIT" \\
  --offset "\$OFFSET" \\
  --max-tokens "\$MAX_TOKENS" \\
  2>&1 | tee -a "\$LOG"

stop_server "\$vllm_pid"
trap - EXIT
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tee -a "\$LOG" || true
log "[done] \$(date -Is)"
EOF
)

tmux new-session -d -s "$SESSION" "bash -lc $(printf '%q' "$cmd")"
echo "Started tmux session: $SESSION"
echo "Log: $LOG"
echo "Model: $MODEL_ID"
echo "MuSiQue examples: $LIMIT offset=$OFFSET"
