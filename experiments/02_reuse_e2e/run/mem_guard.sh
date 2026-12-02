#!/bin/bash
# Memory guard: watches a target PID and immediately brings down its whole process group if
# available RAM drops below the floor.
# Usage: ./mem_guard.sh <target_pid> [min_avail_gb=80] [interval_s=5]
# Any risky serving/experiment job must run under this guard (house safety rule:
#  - never load a model over 14B
#  - an agentic workflow's RAM/VRAM can spike well past what's predicted, so guard
#    conservatively)
set -u
PID=$1
MIN_GB=${2:-80}
INTERVAL=${3:-5}
echo "[mem_guard] watching pid $PID (kill if avail RAM < ${MIN_GB}GB, every ${INTERVAL}s)"
while kill -0 "$PID" 2>/dev/null; do
  AVAIL=$(free -g | awk 'NR==2{print $7}')
  if [ "$AVAIL" -lt "$MIN_GB" ]; then
    echo "[mem_guard] ALERT: avail RAM ${AVAIL}GB < ${MIN_GB}GB — killing process group of $PID"
    PGID=$(ps -o pgid= -p "$PID" | tr -d ' ')
    kill -9 -- "-$PGID" 2>/dev/null || kill -9 "$PID" 2>/dev/null
    echo "[mem_guard] killed at $(date '+%F %T'); avail was ${AVAIL}GB"
    exit 1
  fi
  sleep "$INTERVAL"
done
echo "[mem_guard] target exited normally"
