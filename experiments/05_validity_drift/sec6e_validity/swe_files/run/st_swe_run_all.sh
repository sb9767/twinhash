#!/usr/bin/env bash
# ST-SWE background driver (HPCA'27): replay + analysis.
#
# Live launcher: runs real Docker containers against SWE-bench checkouts, so it is not part of
# run_offline.sh.
#
#   nohup ./st_swe_run_all.sh > run_all.log 2>&1 &
#
# Phase 1: base run (p=0, double execution of reads) for all 15 instances.
# Phase 2: external writer, adversarial "dup" edits, p in {0.01,0.05,0.1} x seeds {1,2,3}.
# Phase 3: external writer, benign "app" (append) edits, p in {0.01,0.05,0.1} x seed 1.
# At most 2 containers at once (--workers 2); every container is removed by the job itself
# (docker rm -f in a finally block) and, as a last resort, by the EXIT trap below.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../../.." && pwd)"
PY="${PYTHON:-python}"
TOOLS="$HERE/.."
OUT="$ROOT/temp/st_swe_work"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/logs"

cleanup() {
  ids=$(docker ps -aq --filter label=st_swe=1)
  if [ -n "$ids" ]; then docker rm -f $ids >/dev/null 2>&1; fi
}
trap cleanup EXIT INT TERM

echo "start $(date -Is)"; df -h / | tail -1
"$PY" "$TOOLS/run/st_swe_replay.py" --workers 2 --modes dup --ps 0.01,0.05,0.1 --seeds 1,2,3 || echo "replay(dup) exit $?"
"$PY" "$TOOLS/run/st_swe_replay.py" --workers 2 --modes app --ps 0.01,0.05,0.1 --seeds 1 || echo "replay(app) exit $?"
"$PY" "$TOOLS/st_swe_analyze.py" > "$OUT/logs/analyze.log" 2>&1 || echo "analyze exit $?"
echo "end $(date -Is)"; df -h / | tail -1
