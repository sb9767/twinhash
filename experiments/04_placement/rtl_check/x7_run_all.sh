#!/usr/bin/env bash
# x7: orchestrates the full OPT RTL-vs-golden-model equivalence check.
#
#   1. generate the trace-derived op streams (tau, AgentBench-LATS-14B; 3
#      capacity-pressure fracs each) and the >=100k-op random stress stream.
#      The trace-derived half uses TieredStore from
#      experiments/common/placement_sim.py. If regeneration fails, this step
#      falls back to the recorded streams under RAW/rev1/x7_rtl/streams/.
#   2. compile the DUT (opt_placement_table.sv + opt_placement_table_rf2_way.sv,
#      from OPT_RTL_DIR, UNMODIFIED, referenced in place) with x7_tb_driver.sv,
#      two ways:
#        - verilator, behavioral fallback way-memory: fast, used for every
#          stream (bulk correctness + throughput)
#        - iverilog with +SRAM_MACRO, optional: only when OPT_SRAM_MODEL points at a
#          foundry memory model and OPT_RTL_DIR holds an RTL copy that
#          instantiates that macro under `ifdef SRAM_MACRO` (neither is public).
#          Very slow under Icarus, so it runs only a small, time-bounded slice
#          of the stress stream.
#   3. run every stream through both, dump responses
#   4. compare every response stream against the golden model (step 3 of the
#      task) and run the trace-vs-simulator consistency check (step 4)
#   5. report throughput (accepted ops/cycle, total cycles, wall time)
#
# Nothing under OPT_RTL_DIR is modified. Bulky intermediates (op streams,
# RTL dumps, simulator builds) land under TEMP; only the small summary CSVs
# (throughput, mismatch, consistency) land under PROCESSED/sec4_opt_rtl_check.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/04_placement/rtl_check -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
PYTHON="${PYTHON:-python}"
IVERILOG="${IVERILOG:-iverilog}"
VVP="${VVP:-vvp}"
VERILATOR="${VERILATOR:-verilator}"
export PYTHONDONTWRITEBYTECODE=1

# OPT_RTL_DIR: directory holding opt_placement_table*.sv. The default is the
# public RTL, which uses a behavioral model for each way's SRAM.
OPT_RTL_DIR="${OPT_RTL_DIR:-$ROOT/src/opt/rtl}"
# Optional Verilog model of a real SRAM macro. It is NDA-restricted, so it has no
# default here. Set it on the command line and never hardcode it into this file.
SRAM="${OPT_SRAM_MODEL:-}"

TOOLS=$HERE
RAW="${TWINHASH_RAW:-$ROOT/results/raw}"
PROCESSED="${TWINHASH_PROCESSED:-$ROOT/results/processed}"
FROZEN_X7="$RAW/rev1/x7_rtl"
FROZEN_STREAMS="$FROZEN_X7/streams"
OUT="$ROOT/temp/x7_rtl"                      # bulky intermediates: streams/responses/build
SUMMARY_OUT="$PROCESSED/sec4_opt_rtl_check"  # small summary CSVs only
STREAMS=$OUT/streams
RESP=$OUT/responses
BUILD=$OUT/build
mkdir -p "$STREAMS" "$RESP" "$BUILD" "$SUMMARY_OUT"

STRESS_RANDOM_OPS=${STRESS_RANDOM_OPS:-100000}
# A prior iverilog+real-macro run of just 500 ops was killed after 12h (far
# slower in practice than the ~0.3s/cycle estimate for this macro's
# behavioral model) -- keep this tiny and wall-clock-bounded, not a rerun of
# that 500-op slice.
MACRO_SLICE_OPS=${MACRO_SLICE_OPS:-5}
MACRO_SLICE_TIMEOUT_S=${MACRO_SLICE_TIMEOUT_S:-120}

echo "=== [1/6] generating op streams ==="
"$PYTHON" "$TOOLS/x7_random_stress.py" --out-prefix "$STREAMS/stress" --n "$STRESS_RANDOM_OPS" || exit 1
if "$PYTHON" "$TOOLS/x7_trace_to_ops.py" --out-dir "$STREAMS" \
     --summary-csv "$SUMMARY_OUT/trace_streams_summary.csv" > "$BUILD/trace_to_ops.log" 2>&1; then
  echo "trace-derived streams regenerated fresh"
else
  echo "x7_trace_to_ops.py could not regenerate the trace-derived streams (see $BUILD/trace_to_ops.log)." \
       "Falling back to the recorded streams at $FROZEN_STREAMS."
  cp -n "$FROZEN_STREAMS"/trace_*.ops "$FROZEN_STREAMS"/trace_*.golden_rsp.csv \
        "$FROZEN_STREAMS"/trace_*.lookup_meta.csv "$STREAMS/" 2>/dev/null
  cp -n "$FROZEN_X7/trace_streams_summary.csv" "$SUMMARY_OUT/trace_streams_summary.csv" 2>/dev/null
fi

TAGS="stress trace_tau_frac001 trace_tau_frac005 trace_tau_frac025 trace_agentbench_lats_14b_frac001 trace_agentbench_lats_14b_frac005 trace_agentbench_lats_14b_frac025"

echo "=== [2/6] building verilator (fallback way-memory) sim ==="
$VERILATOR --binary --timing -Wno-fatal -j 8 \
  --top-module x7_tb_driver -o x7_sim_fallback --Mdir "$BUILD/vfallback" \
  "$OPT_RTL_DIR/opt_placement_table_rf2_way.sv" "$OPT_RTL_DIR/opt_placement_table.sv" "$TOOLS/x7_tb_driver.sv" \
  > "$BUILD/verilator_fallback_build.log" 2>&1
if [ ! -x "$BUILD/vfallback/x7_sim_fallback" ]; then
  echo "FATAL: verilator fallback build failed, see $BUILD/verilator_fallback_build.log"; exit 1
fi

echo "=== [3/6] running every stream through the verilator fallback sim + comparing to the golden model ==="
THROUGHPUT_CSV=$SUMMARY_OUT/throughput.csv
echo "tag,sim,accepted_ops,reset_cycles,total_cycles_after_reset,ops_per_cycle,wall_s" > "$THROUGHPUT_CSV"
MISMATCH_CSV=$SUMMARY_OUT/mismatch_summary.csv
echo "tag,sim,ops,rtl_responses,mismatches,set_conflict_victims,alloc_fail,pass" > "$MISMATCH_CSV"

for tag in $TAGS; do
  OPS_FILE="$STREAMS/$tag.ops"
  [ -f "$OPS_FILE" ] || { echo "missing $OPS_FILE"; continue; }
  RSP_FILE="$RESP/${tag}__fallback.rsp"
  t0=$(date +%s.%N)
  "$BUILD/vfallback/x7_sim_fallback" +OPFILE="$OPS_FILE" +RSPFILE="$RSP_FILE" > "$RESP/${tag}__fallback.log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  if [ $rc -ne 0 ]; then echo "FAIL: verilator run failed for $tag (see $RESP/${tag}__fallback.log)"; fi
  accepted=$(grep -oP 'total_ops=\K[0-9]+' "$RESP/${tag}__fallback.log")
  reset_c=$(grep -oP 'reset_cycles=\K[0-9]+' "$RESP/${tag}__fallback.log")
  wall=$($PYTHON -c "print(f'{$t1-$t0:.3f}')")
  # By construction total_cycles_after_reset == accepted (x7_tb_driver.sv
  # drives exactly one op per cycle, no bubbles, and $fatal's if cmd_ready
  # ever drops after reset), so ops/cycle is exactly 1.0 for any run that
  # completes; guard only against an empty/zero accepted count.
  opc=1.0
  if [ -z "$accepted" ] || [ "$accepted" = "0" ]; then opc=0; fi
  echo "$tag,verilator_fallback,${accepted:-0},${reset_c:-NA},${accepted:-0},$opc,$wall" >> "$THROUGHPUT_CSV"

  cmp_out=$("$PYTHON" "$TOOLS/x7_compare_responses.py" --ops "$OPS_FILE" --rtl-rsp "$RSP_FILE" \
      --mismatches-csv "$BUILD/mismatches_${tag}__fallback.csv" --label "${tag}__fallback")
  echo "$cmp_out"
  n_mm=$(echo "$cmp_out" | grep -oP 'mismatches=\K[0-9]+')
  n_ops=$(echo "$cmp_out" | grep -oP '\bops=\K[0-9]+')
  n_rtl=$(echo "$cmp_out" | grep -oP 'rtl_responses=\K[0-9]+')
  n_victim=$(echo "$cmp_out" | grep -oP 'set_conflict_victims=\K[0-9]+')
  n_allocfail=$(echo "$cmp_out" | grep -oP 'alloc_fail=\K[0-9]+')
  pass="FAIL"; echo "$cmp_out" | grep -q PASS && pass="PASS"
  echo "$tag,verilator_fallback,$n_ops,$n_rtl,$n_mm,$n_victim,$n_allocfail,$pass" >> "$MISMATCH_CSV"
done

echo "=== [4/6] trace-vs-simulator consistency check (step 4) ==="
"$PYTHON" "$TOOLS/x7_consistency_check.py" --streams-dir "$STREAMS" \
  --tags trace_tau_frac001 trace_tau_frac005 trace_tau_frac025 \
         trace_agentbench_lats_14b_frac001 trace_agentbench_lats_14b_frac005 trace_agentbench_lats_14b_frac025 \
  --out-csv "$SUMMARY_OUT/consistency_summary.csv"

if [ -z "$SRAM" ] || [ ! -f "$SRAM" ]; then
  echo "=== [5/6] skipped: OPT_SRAM_MODEL not set or not found -- no real-macro confirmation slice run ==="
else
  echo "=== [5/6] building + running iverilog +SRAM_MACRO confirmation slice (real vendor SRAM model, referenced in place; $MACRO_SLICE_OPS ops, ${MACRO_SLICE_TIMEOUT_S}s wall-clock cap -- slow simulator, kept small on purpose) ==="
  head -n "$MACRO_SLICE_OPS" "$STREAMS/stress.ops" > "$STREAMS/macro_slice.ops"
  $IVERILOG -g2012 -DSRAM_MACRO -Dno_mem_message -s x7_tb_driver -o "$BUILD/x7_sim_macro.out" \
    "$SRAM" "$OPT_RTL_DIR/opt_placement_table_rf2_way.sv" "$OPT_RTL_DIR/opt_placement_table.sv" "$TOOLS/x7_tb_driver.sv" \
    > "$BUILD/iverilog_macro_build.log" 2>&1
  if [ ! -f "$BUILD/x7_sim_macro.out" ]; then
    echo "FATAL: iverilog macro build failed, see $BUILD/iverilog_macro_build.log"; exit 1
  fi
  t0=$(date +%s.%N)
  timeout "$MACRO_SLICE_TIMEOUT_S" "$VVP" "$BUILD/x7_sim_macro.out" +OPFILE="$STREAMS/macro_slice.ops" +RSPFILE="$RESP/macro_slice__realsram.rsp" \
    > "$RESP/macro_slice__realsram.log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  if [ $rc -eq 124 ]; then
    echo "TIMEOUT: iverilog+real-macro run did not finish $MACRO_SLICE_OPS ops in ${MACRO_SLICE_TIMEOUT_S}s (see $RESP/macro_slice__realsram.log) -- reporting what it emitted before the kill."
  elif [ $rc -ne 0 ]; then
    echo "FAIL: iverilog macro run failed (see $RESP/macro_slice__realsram.log)"
  fi
  accepted=$(grep -oP 'total_ops=\K[0-9]+' "$RESP/macro_slice__realsram.log" || true)
  reset_c=$(grep -oP 'reset_cycles=\K[0-9]+' "$RESP/macro_slice__realsram.log" || true)
  wall=$($PYTHON -c "print(f'{$t1-$t0:.3f}')")
  echo "macro_slice,iverilog_realsram,${accepted:-0},${reset_c:-NA},${accepted:-0},1.0,$wall" >> "$THROUGHPUT_CSV"
  if [ -s "$RESP/macro_slice__realsram.rsp" ]; then
    cmp_out=$("$PYTHON" "$TOOLS/x7_compare_responses.py" --ops "$STREAMS/macro_slice.ops" --rtl-rsp "$RESP/macro_slice__realsram.rsp" \
        --mismatches-csv "$BUILD/mismatches_macro_slice__realsram.csv" --label "macro_slice__realsram")
    echo "$cmp_out"
    n_mm=$(echo "$cmp_out" | grep -oP 'mismatches=\K[0-9]+')
    n_ops=$(echo "$cmp_out" | grep -oP '\bops=\K[0-9]+')
    n_rtl=$(echo "$cmp_out" | grep -oP 'rtl_responses=\K[0-9]+')
    n_victim=$(echo "$cmp_out" | grep -oP 'set_conflict_victims=\K[0-9]+')
    n_allocfail=$(echo "$cmp_out" | grep -oP 'alloc_fail=\K[0-9]+')
    pass="FAIL"; echo "$cmp_out" | grep -q PASS && pass="PASS"
    echo "macro_slice,iverilog_realsram,$n_ops,$n_rtl,$n_mm,$n_victim,$n_allocfail,$pass" >> "$MISMATCH_CSV"
  else
    echo "macro_slice,iverilog_realsram,$MACRO_SLICE_OPS,0,NA,NA,NA,INCOMPLETE" >> "$MISMATCH_CSV"
  fi
fi

echo "=== [6/6] summary ==="
echo "--- throughput ($THROUGHPUT_CSV) ---"
column -s, -t "$THROUGHPUT_CSV"
echo "--- mismatches ($MISMATCH_CSV) ---"
column -s, -t "$MISMATCH_CSV"
echo "--- consistency ($SUMMARY_OUT/consistency_summary.csv) ---"
column -s, -t "$SUMMARY_OUT/consistency_summary.csv"
echo "done."
