#!/bin/bash
# E10 extension 2: a runner that drives AFlow (ICLR'25 Oral MCTS workflow optimizer)
# against a local Qwen3-14B + the T0 response-cache proxy.
#
# Hypothesis: every round, AFlow re-runs a "slightly modified, almost-identical workflow"
# against the same validation problems (scripts/prompts/optimize_prompt.py's
# WORKFLOW_INPUT explicitly instructs the optimizing LLM that "Only one detail point can
# be modified at a time...no more than 5 lines" -- so the workflow mostly stays the same
# across rounds). This experiment's claim is that this makes LLM prompt/response
# duplication across rounds structurally large, with a lot of room for T0 (response
# reuse) to recover.
#
# Scope (v1): hooks only T0 (response reuse). The P-Object hook for AFlow's internal
# code-execution operators (Programmer/Test) is outside this script -- not wired in.
#
# Extension (v2): CAMPAIGN=v2 adds T3 (P-Object tool-layer) instrumentation --
# aflow_patches.py's patch_p_object_hooks() (now at src/integration/aflow/patches.py)
# hooks the Programmer/Test operators plus the HumanEval/MATH/HotpotQA graders, 5 hook
# points total (env AFLOW_P_OBJECT_MODE={off,observe,memoize}). v1 (CAMPAIGN=v1, the
# default) always keeps this hook off and is otherwise unchanged -- it never touches
# e10_aflow_t0's results/behavior. v2's results go to a separate tree, $RAW/e10_aflow_v2/.
#
# Assumes the server (:8010) is already up (this script never starts or stops SGLang
# itself -- unlike some of the other E9/E10 launchers). The only thing it manages itself
# is the T0 proxy (:8020).
#
# arm: baseline (T0_CACHE=off, the proxy is up but is a pure reverse proxy with no
#      caching logic) vs cache (T0_CACHE=on). AFlow's own config base_url points at the
#      same proxy :8020/v1 in both arms -- the only thing that distinguishes the arms is
#      the proxy's own T0_CACHE mode (render_aflow_config.py's config2.yaml is rendered
#      once, the same way regardless of arm).
#
# optimized_path caution (important -- confirmed in the code, and reconfirmed by a bug
# actually found during a GPU smoke run):
# GraphUtils.load_graph() dynamically imports
# f"{optimized_path}/{dataset}/workflows/round_N/graph" via __import__() -- optimized_path
# is not "an output directory," it's a Python namespace-package path. The first version
# isolated this as optimized_path="workspace_runs/<run_id>" and confirmed round_1 loaded
# fine, but the GPU smoke run broke starting at round_2 with
# `No module named 'workspace.HumanEval.workflows.round_2'` (round-1 validation on 5
# problems plus the optimizer generating a <modification> both worked fine, and the proxy
# showed 7 calls with 1 cache-arm hit confirmed -- the T0 plumbing itself was never the
# problem).
#
# Root cause (scripts/prompts/optimize_prompt.py:51-59, WORKFLOW_TEMPLATE): when a round
# is generated, write_graph_files() writes graph.py "as a real file" from this template,
# and the file's own content hardcodes the literal string "workspace," regardless of
# optimized_path --
#   import workspace.{dataset}.workflows.template.operator as operator
#   import workspace.{dataset}.workflows.round_{round}.prompt as prompt_custom
# round_1 (a static template already committed in the repo) happens to succeed at this
# hardcoded import (the original workspace/<Bench>/workflows/round_1/ always exists
# alongside it). From round_2 on, AFlow's write_graph_files() writes round_2/prompt.py
# only into our isolated copy (workspace_runs/<run_id>/...), but the
# "workspace.<Bench>.workflows.round_2.prompt" that file imports doesn't exist anywhere
# (the original workspace/<Bench>/ obviously has no round_2, and GraphUtils's dynamic
# __import__ does follow optimized_path, but the import statement "inside" the generated
# file does not) -- ImportError.
#
# The fix: instead of changing optimized_path itself, make the CWD this script runs from
# (= sys.path[0]) an arm-specific mirror directory, and inside that mirror use AFlow's own
# default ("workspace") for optimized_path -- that makes the hardcoded "workspace.*"
# imports and GraphUtils's dynamic import always point at "the same place," which makes
# the dual-path problem disappear entirely. Concretely, under arm_runs/<run_id>/:
#   - run.py            : a real file copy (never a symlink! confirmed: python resolves a
#                          symlink at the script's own path and sets sys.path[0] to the
#                          "real target directory," not the link itself -- so if run.py
#                          were a symlink, sys.path[0] would fall back to AFlow's own root
#                          and the whole isolation would be voided. By contrast, a module
#                          imported from "inside" scripts/benchmarks/data/config is fine
#                          even through a symlinked intermediate path (a special case that
#                          only applies to how sys.path[0] itself gets computed --
#                          verified directly in a scratch directory).
#   - scripts,benchmarks,data,config : symlinked from $AF (read-only shared, no need to
#                          copy).
#   - workspace/<Bench>  : a real copy from $AF/workspace/<Bench> (writable, isolated per
#                          arm).
# So run_arm() runs it as `cd arm_runs/<run_id> && python run.py ... --optimized_path workspace`.
#
# Safety/lessons (reused from what's already verified in the other E9/E10 launchers):
#   - the proxy is restarted per arm (= cache reset), SIGKILL + an ss port-ownership check
#     (blocks a stale proxy from serving silently under a new arm).
#   - in-band guard: each arm's own proxy_log traffic must be > 0 (blocks a silent bypass).
#   - 14B and under only. Run this script under mem_guard.
#   - timeout is given -k (kill-after) so a child that ignores SIGTERM (e.g. Programmer's
#     own ProcessPoolExecutor) doesn't linger -- AFlow itself has no such zombie
#     prevention.
#
# Usage:
#   DRY_RUN=1 SMOKE=1 bash run_aflow_cells.sh   # no server needed: verifies the proxy/
#                                                # config/dataset/import chain only, just
#                                                # checking that the LLM call fails cleanly
#                                                # with connection-refused
#   SMOKE=1 bash run_aflow_cells.sh              # with a server up: 1 bench x max_rounds=2 x validation=5
#   BENCHES="HumanEval MATH HotpotQA" bash run_aflow_cells.sh   # the real sweep (v1, T0-only)
#
#   CAMPAIGN=v2 SMOKE=1 VALIDATION_N_SMOKE=3 bash run_aflow_cells.sh
#       # v2 smoke: baseline(observe+T0 off)/joint(memoize+T0 on), writes only to
#       # $RAW/e10_aflow_v2_smoke/ (never the campaign dir -- keeps it uncontaminated)
#   CAMPAIGN=v2 VALIDATION_ROUNDS=2 BENCHES="HumanEval MATH HotpotQA" \
#     bash run_aflow_cells.sh    # the real v2 campaign -> $RAW/e10_aflow_v2/
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
AF="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/AFlow"
PYAF="$AF/.venv/bin/python"
PROXY="$ROOT/src/oit/response_proxy.py"
RENDER_CONFIG="$HERE/render_aflow_config.py"
PREPARE_DATA="$HERE/prepare_aflow_datasets.py"
ENERGY_MON="$HERE/run_with_gpu_cpu_energy_monitor.py"
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
# CAMPAIGN=v1 (default): 100% identical to the original T0-only campaign (e10_aflow_t0,
# arm baseline/cache, the p_object hook always off) -- this branch touches neither the
# result path nor the behavior. CAMPAIGN=v2: adds the T3 hook, arm baseline/joint,
# results go to a fully separate tree (e10_aflow_v2).
CAMPAIGN="${CAMPAIGN:-v1}"
case "$CAMPAIGN" in
  v1) OUT=$RAW/e10_aflow_t0 ;;
  # OUT_OVERRIDE: for writing v2's exact same behavior (T3 hook included) to a separate
  # result tree. (used by the serving-cap sweep: a capped-condition run must never mix
  # into e10_aflow_v2's free-running statistics)
  v2) OUT=${OUT_OVERRIDE:-$RAW/e10_aflow_v2} ;;
  *) echo "[aflow] unknown CAMPAIGN=$CAMPAIGN (only v1|v2 supported)"; exit 1 ;;
esac
SGLANG_PORT="${SGLANG_PORT:-8010}"
PROXY_PORT="${PROXY_PORT:-8020}"

DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"
BENCHES="${BENCHES:-HumanEval MATH HotpotQA}"
MAX_ROUNDS="${MAX_ROUNDS:-6}"
VALIDATION_N="${VALIDATION_N:-15}"
VALIDATION_ROUNDS="${VALIDATION_ROUNDS:-1}"
SAMPLE="${SAMPLE:-4}"
REPEATS="${REPEATS:-2}"
RUN_TIMEOUT="${RUN_TIMEOUT:-10800}"
SKIP_DONE="${SKIP_DONE:-1}"

if [ "$SMOKE" = "1" ]; then
  # A smoke run never writes into the campaign directory (OUT) -- fully isolated into its
  # own separate tree (precedent for SKIP_DONE contamination: an earlier smoke run once
  # left a DONE marker in the real campaign dir, and the real run mistook it for
  # already-done and skipped it).
  OUT="${OUT}_smoke"
  BENCHES="${SMOKE_BENCH:-HumanEval}"
  MAX_ROUNDS=2
  VALIDATION_N="${VALIDATION_N_SMOKE:-5}"
  REPEATS=1
  RUN_TIMEOUT="${RUN_TIMEOUT_SMOKE:-1800}"
  echo "[aflow] SMOKE MODE: out=$OUT bench=$BENCHES max_rounds=$MAX_ROUNDS validation_n=$VALIDATION_N repeats=1"
fi
if [ "$DRY_RUN" = "1" ]; then
  RUN_TIMEOUT="${RUN_TIMEOUT_DRY:-60}"
  echo "[aflow] DRY_RUN: skipping the sglang readiness check, timeout=${RUN_TIMEOUT}s (expecting a fast connection-refused)"
fi

mkdir -p "$OUT"
[ -x "$PYAF" ] || { echo "[aflow] no AFlow venv: $PYAF (run setup_aflow_env.sh first)"; exit 1; }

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

PROXY_PID=""
cleanup() { [ -n "$PROXY_PID" ] && kill -9 "$PROXY_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT

if [ "$DRY_RUN" != "1" ]; then
  echo "[aflow] checking sglang :$SGLANG_PORT readiness (starting/stopping it is not this script's job)"
  waited=0
  until curl -fsS -X POST "http://127.0.0.1:$SGLANG_PORT/flush_cache" >/dev/null 2>&1; do
    sleep 3; waited=$((waited + 3))
    [ $waited -ge 60 ] && { echo "[aflow] sglang :$SGLANG_PORT not responding -- the server must already be up (this script never starts it)"; exit 1; }
  done
  echo "[aflow] sglang ready (${waited}s)"
fi

start_proxy() {
  local mode=$1 log=$2
  T0_CACHE="$mode" T0_LISTEN_HOST=127.0.0.1 T0_LISTEN_PORT=$PROXY_PORT \
    T0_UPSTREAM_BASE="http://127.0.0.1:$SGLANG_PORT" T0_LOG_PATH="$log" \
    "$PYAF" "$PROXY" > "$OUT/proxy_current.log" 2>&1 &
  PROXY_PID=$!
  local w=0
  until curl -fsS "http://127.0.0.1:$PROXY_PORT/__t0_health" >/dev/null 2>&1; do
    kill -0 "$PROXY_PID" 2>/dev/null || { echo "[aflow] proxy($mode) died on startup"; return 1; }
    sleep 1; w=$((w + 1)); [ $w -ge 60 ] && { echo "[aflow] proxy($mode) startup timeout"; return 1; }
  done
  local bound
  bound=$(ss -ltnp 2>/dev/null | grep ":$PROXY_PORT " | grep -oP 'pid=\K[0-9]+' | head -1)
  if [ -n "$bound" ] && [ "$bound" != "$PROXY_PID" ]; then
    echo "[aflow] proxy PORT MISMATCH (stale proxy pid=$bound) -- killing it and failing this arm" >&2
    kill -9 "$bound" "$PROXY_PID" 2>/dev/null; PROXY_PID=""; return 1
  fi
  kill -0 "$PROXY_PID" 2>/dev/null || { echo "[aflow] proxy($mode) died post-healthcheck"; return 1; }
}
stop_proxy() { [ -n "$PROXY_PID" ] && { kill -9 "$PROXY_PID" 2>/dev/null; wait "$PROXY_PID" 2>/dev/null; }; PROXY_PID=""; }

echo "[aflow] preparing datasets (validation_n=$VALIDATION_N)"
"$PYAF" "$PREPARE_DATA" --validation-n "$VALIDATION_N" --benchmarks $BENCHES || { echo "[aflow] dataset prep failed"; exit 1; }

echo "[aflow] rendering config2.yaml (base_url=http://127.0.0.1:$PROXY_PORT/v1, model=qwen3-14b)"
AFLOW_API_BASE="http://127.0.0.1:$PROXY_PORT/v1" AFLOW_MODEL_NAME="qwen3-14b" \
  AFLOW_API_KEY="EMPTY" AFLOW_TEMPERATURE="0" \
  python3 "$RENDER_CONFIG" --out "$AF/config/config2.yaml" || exit 1

run_arm() {
  local bench=$1 label=$2 t0_mode=$3 p_object_mode=$4 repeat=$5
  local arm_dir="$OUT/$bench/${label}_r${repeat}"
  if [ "$SKIP_DONE" = "1" ] && [ -f "$arm_dir/DONE" ]; then
    echo "[aflow][$bench][r$repeat][$label] SKIP (DONE marker exists)"
    return 0
  fi
  mkdir -p "$arm_dir"
  cp "$AF/config/config2.yaml" "$arm_dir/config2.snapshot.yaml"

  local run_id="${bench}_${label}_r${repeat}"
  local arm_root="$AF/arm_runs/$run_id"
  rm -rf "${arm_root:?}"
  mkdir -p "$arm_root"
  # run.py must always be a real file copy (a symlink would send sys.path[0] back to
  # AFlow's own root and break the isolation -- see the header comment above, verified
  # directly in a scratch directory).
  # Injects, at the very top of run.py, the monkeypatch for the 2 defects confirmed by log
  # forensics on the real run (MATH context-length 400, HotpotQA prompt.py SyntaxError) --
  # AFlow's own source is left untouched (scripts/ is still a symlink); only this copy
  # gets wrapped.
  # AFLOW_PATCHES=0 disables it, for the original unpatched behavior
  # (reproduction/comparison).
  if [ "${AFLOW_PATCHES:-1}" = "1" ]; then
    {
      printf '%s\n' \
        "import sys as _aflow_patch_sys" \
        "_aflow_patch_sys.path.insert(0, '$ROOT/src')" \
        "from integration.aflow import patches as _aflow_patches" \
        "_aflow_patches.apply_all_patches()" \
        "del _aflow_patch_sys, _aflow_patches"
      cat "$AF/run.py"
    } > "$arm_root/run.py"
  else
    cp "$AF/run.py" "$arm_root/run.py"
  fi
  # Read-only shared packages are symlinked (no need to copy, importing is fine through a
  # symlinked intermediate path).
  ln -s "$AF/scripts" "$arm_root/scripts"
  ln -s "$AF/benchmarks" "$arm_root/benchmarks"
  ln -s "$AF/data" "$arm_root/data"
  ln -s "$AF/config" "$arm_root/config"
  # workspace/<Bench> is the only thing actually copied -- it's the one place that gets
  # written to every round, and since this runs with optimized_path="workspace" (AFlow's
  # own default), AFlow's own hardcoded "workspace.<Bench>..." import in its generated
  # files always points at the same real path.
  mkdir -p "$arm_root/workspace"
  cp -r "$AF/workspace/$bench" "$arm_root/workspace/$bench"

  start_proxy "$t0_mode" "$arm_dir/proxy_log.jsonl" || return 1

  echo "[aflow][$bench][r$repeat][$label] starting (T0=$t0_mode p_object=$p_object_mode max_rounds=$MAX_ROUNDS validation_n=$VALIDATION_N)"
  local cmd=(
    "$PYAF" run.py --dataset "$bench"
    --opt_model_name qwen3-14b --exec_model_name qwen3-14b
    --max_rounds "$MAX_ROUNDS" --validation_rounds "$VALIDATION_ROUNDS"
    --sample "$SAMPLE" --optimized_path workspace
  )
  date +%s > "$arm_dir/run_start_epoch.txt"
  # AFLOW_P_OBJECT_MODE/_BENCH are scoped to just this command (and its children --
  # energy monitor -> timeout -> run.py), same convention as start_proxy's T0_CACHE=...
  # prefix. BENCH also gets picked up by aflow_patches._infer_bench_from_argv() from
  # --dataset, but it's passed explicitly here too, defensively.
  ( cd "$arm_root" && AFLOW_P_OBJECT_MODE="$p_object_mode" AFLOW_P_OBJECT_BENCH="$bench" \
      "$PYAF" "$ENERGY_MON" \
      --out "$arm_dir/energy.csv" --samples-out "$arm_dir/energy_samples.csv" \
      --idle-seconds 2 --sample-interval 0.2 \
      -- timeout -k 30 "$RUN_TIMEOUT" "${cmd[@]}" \
  ) > "$arm_dir/run.log" 2>&1
  local status=$?
  stop_proxy

  local plines
  plines=$(wc -l < "$arm_dir/proxy_log.jsonl" 2>/dev/null || echo 0)
  if [ "${plines:-0}" -eq 0 ]; then
    echo "[aflow][$bench][r$repeat][$label] WARN: proxy traffic 0 -- suspected bypass or server not up"
    [ "$DRY_RUN" != "1" ] && status=97
  fi

  if [ -d "$arm_root/workspace/$bench/workflows" ]; then
    cp -r "$arm_root/workspace/$bench/workflows" "$arm_dir/workflows"
  fi
  if [ -f "$arm_root/tool_events.jsonl" ]; then
    cp "$arm_root/tool_events.jsonl" "$arm_dir/tool_events.jsonl"
  fi
  rm -rf "${arm_root:?}"

  if [ $status -eq 0 ]; then
    echo "[aflow][$bench][r$repeat][$label] done (proxy_lines=$plines)"
    date +%s > "$arm_dir/DONE"
  else
    echo "[aflow][$bench][r$repeat][$label] status=$status (proxy_lines=$plines) -- tail:"
    tail -25 "$arm_dir/run.log"
  fi
  return $status
}

FAIL=0
for bench in $BENCHES; do
  for repeat in $(seq "${REP_START:-1}" "$REPEATS"); do
    if [ "$CAMPAIGN" = "v1" ]; then
      # Unchanged from the original: p_object_mode=off is fixed (the 4th argument) --
      # since the hook itself never gets installed, e10_aflow_t0's behavior/results are
      # 100% identical to before this extension.
      arm1=baseline; arm2=cache
      run_arm "$bench" "$arm1" off off "$repeat"
      st1=$?
      run_arm "$bench" "$arm2" on off "$repeat"
      st2=$?
    else
      # v2: baseline=observe (verify only, no serving, T0 also off -- a pure, uncorrected
      #     baseline) joint=memoize (serving, T0 also on) -- both cache layers on together.
      arm1=baseline; arm2=joint
      st1=0; st2=0
      # ARMS_ONLY: for when only one arm is needed, e.g. a replay capture (unset means
      # both, same as before)
      case "${ARMS_ONLY:-both}" in
        baseline) run_arm "$bench" "$arm1" off observe "$repeat"; st1=$? ;;
        joint)    run_arm "$bench" "$arm2" on memoize "$repeat"; st2=$? ;;
        *)        run_arm "$bench" "$arm1" off observe "$repeat"; st1=$?
                  run_arm "$bench" "$arm2" on memoize "$repeat"; st2=$? ;;
      esac
    fi
    if [ "$DRY_RUN" = "1" ]; then
      echo "[aflow][$bench][r$repeat] DRY_RUN result status: $arm1=$st1 $arm2=$st2 (nonzero is fine -- connection-refused is expected)"
    else
      [ $st1 -ne 0 ] && FAIL=$((FAIL + 1))
      [ $st2 -ne 0 ] && FAIL=$((FAIL + 1))
    fi
  done
done

cleanup; trap - EXIT
echo "[aflow] fail_count=$FAIL"
echo "[aflow] ALL DONE rc=$FAIL"
exit $FAIL
