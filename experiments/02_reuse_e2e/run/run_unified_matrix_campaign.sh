#!/bin/bash
# Unified matrix campaign (Phase B/C main experiment): 4 policies x 4 workloads x
# {observe, memoize}, n=10, Qwen3-14B (keeping the hard limit) + 5 energy-paired cells
# (nvidia-smi+RAPL).
# Output: $RAW/unified_matrix_14b/, $RAW/unified_energy_pairs/
# Run this under mem_guard. Starts WebShop Flask (:3000) and SGLang (:8010) itself.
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
WEBSHOP_PYTHON="${WEBSHOP_PYTHON:-python3}"
CONFIG="$HERE/qwen3_14b_unified_n10.yaml"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
OUT="$RAW/unified_matrix_14b"
EOUT="$RAW/unified_energy_pairs"
mkdir -p "$OUT" "$EOUT"

# 1) SGLang B2 server (Qwen3-14B)
MODEL=Qwen/Qwen3-14B SERVED_MODEL=qwen3-14b PORT=8010 MEM_FRACTION=0.75 \
  bash "$AB/scripts/start_official_backend.sh" B2_SGLang \
  > "$OUT/sglang_server.log" 2>&1 &
SRV=$!
# 2) WebShop Flask (:3000, CPU)
( cd "$WS" && exec "$WEBSHOP_PYTHON" -m web_agent_site.app ) > "$OUT/webshop_server.log" 2>&1 &
WSRV=$!
trap 'kill $SRV $WSRV 2>/dev/null; wait 2>/dev/null' EXIT

waited=0
until curl -fsS -X POST http://127.0.0.1:8010/flush_cache >/dev/null 2>&1; do
  kill -0 "$SRV" 2>/dev/null || { echo "[campaign] sglang died"; exit 1; }
  sleep 15; waited=$((waited + 15))
  [ $waited -ge 2400 ] && { echo "[campaign] sglang timeout"; exit 1; }
done
echo "[campaign] sglang ready (${waited}s)"
waited=0
until curl -fsS http://127.0.0.1:3000/ >/dev/null 2>&1; do
  kill -0 "$WSRV" 2>/dev/null || { echo "[campaign] webshop died (continuing, webshop cells excluded)"; break; }
  sleep 10; waited=$((waited + 10))
  [ $waited -ge 600 ] && { echo "[campaign] webshop timeout (continuing, cells excluded)"; break; }
done
curl -fsS http://127.0.0.1:3000/ >/dev/null 2>&1 && echo "[campaign] webshop ready" && WEBSHOP_OK=1 || WEBSHOP_OK=0

AGENTS_ALL="react_hotpotqa reflexion_hotpotqa lats_hotpotqa llmcompiler_hotpotqa react_math reflexion_math lats_math react_humaneval reflexion_humaneval lats_humaneval"
if [ "$WEBSHOP_OK" = "1" ]; then
  AGENTS_ALL="$AGENTS_ALL react_webshop reflexion_webshop lats_webshop llmcompiler_webshop"
fi

# 3) matrix, 2 passes (observe, memoize) -- called directly here (same arguments,
#    timeout 3600) instead of through the other driver, which hardcodes timeout 900 and
#    the model label.
run_pass() {
  local pmode=$1 label=$2
  local csv="$OUT/${label}_raw.csv"
  rm -f "$csv" "${csv%.csv}.events.jsonl"
  mkdir -p "$OUT/logs_$label"
  for agent in $AGENTS_ALL; do
    echo "[campaign][$label] $agent"
    ( cd "$AB" && timeout 3600 "$PYAB" scripts/agentbench_probe.py \
        --agent "$agent" --config "$CONFIG" \
        --output-csv "$csv" \
        --backend-label "$label" \
        --model-label qwen3-14b --samples-label n10 \
        --p-object-mode "$pmode" --canonical-prefix-mode off \
      ) > "$OUT/logs_$label/${agent}.log" 2>&1 || echo "[campaign][$label] $agent FAILED (continuing)"
  done
}
run_pass observe P_Object_observe
run_pass memoize P_Object_memoize

# 4) 5 energy-paired cells (the pair script has flush/alternation/the energy monitor
#    built in)
for agent in lats_hotpotqa react_webshop lats_webshop react_humaneval lats_math; do
  case "$agent" in *webshop*) [ "$WEBSHOP_OK" = "1" ] || continue;; esac
  echo "[campaign][energy] $agent"
  CONFIG="$CONFIG" \
  OUT_DIR="$EOUT/$agent" \
  AGENTS="$agent" \
  MODES="observe memoize" \
  REPEATS=2 \
  ALTERNATE_MODE_ORDER=1 \
  ENERGY_MONITOR=1 \
  RUN_TIMEOUT=3600 \
  BACKEND_LABEL=B2_SGLang \
  MODEL_LABEL=qwen3-14b \
  SAMPLES_LABEL=n10 \
  bash "$AB/scripts/run_pobject_pair.sh" || echo "[campaign][energy] $agent FAILED (continuing)"
done

kill "$SRV" "$WSRV" 2>/dev/null
wait 2>/dev/null
echo "[campaign] ALL DONE"
