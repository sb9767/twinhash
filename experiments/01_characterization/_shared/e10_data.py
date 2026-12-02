#!/usr/bin/env python3
"""Shared loader for the newer E10 systems (AB-MCTS / AFlow / LATS width sweep).

Plays the same role for AB-MCTS (RAW/abmcts_probe/) / AFlow (RAW/e10_aflow_t0/) / the LATS
width sweep (RAW/e10_width_sweep/) that figdata.py plays for the tau/AgentFlow/AgentBench/
SWE traces. Several figures each use at least one of these three systems, so this module
implements the loading once and shares it.

A background rerun queue was still running when this was written, so some arms may not
exist yet (skipped) or may be added later -- every loader here glob-scans its directory and
returns only the "reps that are actually available" (nothing hardcoded). Rebuilding
automatically picks up any newly-arrived rep.

Reused (read-only, these parsers already existed and are called as-is):
  - analyze_aflow_run.py::discover_rows / proxy_stats
  - analyze_e9_t0.py::discover_matrix_rows
AB-MCTS gets its own dedicated loader (load_abmcts_reps): its results.csv uses a different
schema from AgentBench's agentbench_object_trace_v1 (e.g. "p_object_eligible" vs
"p_object_eligible_calls"), so reusing analyze_e9_t0.build_row_from_dir() as-is would read
the wrong column names and silently produce empty values -- so this one source, which
shares the same file-naming convention (results.csv/energy.csv/proxy_log.jsonl) but not the
column names, gets its own reader.

"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this _shared/ directory
from analyze_aflow_run import build_row as _aflow_build_row  # noqa: E402
from analyze_aflow_run import discover_rows as _aflow_discover_rows  # noqa: E402
from analyze_aflow_run import proxy_stats  # noqa: E402
from analyze_e9_t0 import discover_matrix_rows  # noqa: E402


def _read_last_csv_row(path: Path) -> dict:
    if not path.exists():
        return {}
    # utf-8-sig: BOM-tolerant read (same rationale as figdata.py::read_rows) -- a no-op on
    # the un-BOM'd external results.csv/energy.csv files this actually reads today.
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    return rows[-1] if rows else {}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a background rerun queue may still be writing it -- ignore a truncated last line
    return out


def load_tool_events(arm_dir: Path) -> list[dict]:
    """Returns arm_dir/tool_events.jsonl as-is -- the newer log dedicated to v2-campaign
    (T3 tool instrumentation).

    The 14-field schema shared by aflow_patches.py (AFlow) and
    run_abmcts_probe.py::record_tool_event() (AB-MCTS): ts, mode, bench, tool,
    input_digest, output_digest, output_bytes, elapsed_s, eligible, hit, verified,
    mismatch, served, error. ts is that call's "end" time (record_tool_event() stamps
    time.time() right after computing elapsed_s -- same convention as the response-cache
    proxy's own log_call()); verified/mismatch answer "for a call that hit but was not
    served (observed only), did recomputing it actually match the previously stored
    value, or not" (only meaningful on the baseline/observe arm -- on the memoize/joint arm
    a hit is served immediately, so there is no recomputation at all, and this is always
    False there -- see run_abmcts_probe.py::record_tool_event()). If error is set,
    output_digest=="" and both verified/mismatch are False (the recomputation itself
    failed, so there is no basis to judge safety) -- the caller decides whether to include
    such an event in its own reuse/duplication judgment (a caller that only cares about
    elapsed time, like m1-style consumers, includes error events too; one measuring
    content reuse, like m2/e1/e2-style consumers, excludes them -- see each file's own
    docstring). Both AFlow v2 and AB-MCTS v2 share this same filename convention (confirmed
    directly from campaign.log), so one system-agnostic reader is enough -- the caller
    already builds the path from its own arm-directory convention
    (AFLOW_V2_DIR/<bench>/<arm>_r<N>, ABMCTS_V2_DIR/<workload>/<arm>_r<N>).
    """
    return _read_jsonl(arm_dir / "tool_events.jsonl")


# ---------------------------------------------------------------------------
# Run-local T0 proxy replay fix:
# the response-cache proxy's STORE is process-resident, so for any number of reasons (e.g.
# leftover state from an earlier attempt in the same arm directory, or an accidental port
# collision with another launcher) its cache can carry over across a rep/arm boundary --
# showing up as "a key with zero misses in its own log registering a hit" (measured: 26
# such keys in e10_aflow_t0/HumanEval/cache_r1). Using analyze_*.py::proxy_stats()'s
# pre-aggregated totals (a global hit sum) as-is would include these carried-over hits too,
# which can push hits past dup (=cacheable-uniq) -- so e10.py/m2.py share this module's own
# function, which replays each rep's proxy_log.jsonl directly.
# ---------------------------------------------------------------------------

def run_local_proxy_stats(arm_dir: Path) -> dict[str, int]:
    """Replays proxy_log.jsonl from the start, in order, producing run-local statistics
    judged only against this log itself. Redefines uniq/hit purely by whether a key is
    seen "for the first time within this log":
      - first appearance = run_local_uniq (even if that very appearance is already a hit
        (=carried over), it only counts toward uniq, never toward the run_local_hits
        numerator -- that appearance is "state this run inherited," not "a new repeat this
        run created").
      - a second-or-later appearance counts toward run_local_hits only if
        cache_result=='hit' (a livelock_break is not treated as a hit here either, matching
        analyze_aflow_run.py::proxy_stats()).
      - warm_start_hits: the number of keys whose very first appearance was already a hit
        (carryover transparency -- exposed as-is as its own column in e10.py's CSV).
    An event with an empty key_sha256 (e.g. a T0_CACHE=off log) cannot be told apart from
    any other, so it is always treated as a "first appearance" (never counted as a repeat --
    the same no-overclaiming principle that makes proxy_stats() drop such a key from its
    unique_keys set entirely; this is the same conservative treatment).

    Returns: {"cacheable": int, "run_local_uniq": int, "run_local_hits": int,
    "warm_start_hits": int}.
    """
    seen: set[str] = set()
    cacheable = run_local_uniq = run_local_hits = warm_start_hits = 0
    for e in _read_jsonl(arm_dir / "proxy_log.jsonl"):
        if not e.get("cacheable"):
            continue
        cacheable += 1
        key = e.get("key_sha256")
        result = e.get("cache_result")
        first_seen = not key or key not in seen
        if key:
            seen.add(key)
        if first_seen:
            run_local_uniq += 1
            if result == "hit":
                warm_start_hits += 1
        elif result == "hit":
            run_local_hits += 1
    return {
        "cacheable": cacheable, "run_local_uniq": run_local_uniq,
        "run_local_hits": run_local_hits, "warm_start_hits": warm_start_hits,
    }


# ---------------------------------------------------------------------------
# AB-MCTS -- RAW/abmcts_probe/<workload>/{baseline,joint}_r{N}/
# ---------------------------------------------------------------------------
ABMCTS_DIR = RAW / "abmcts_probe"
ABMCTS_WORKLOADS = ["hotpotqa", "math", "humaneval"]
_ABMCTS_ARM_RE = re.compile(r"(baseline|joint)_r(\d+)")


def load_abmcts_reps(workload: str) -> dict[str, list[dict]]:
    """Scans one workload's baseline/joint reps.

    Returns: {"baseline": [rep, ...], "joint": [rep, ...]}, rep = {
      "repeat": int, "dir": Path, "status": str (results.csv's status column, "" if none),
      "result": {..results.csv's last row..}, "energy": {..energy.csv's last row..},
      "events": [...results.events.jsonl...], "proxy": {..proxy_stats(proxy_log.jsonl)..}}

    An underscore-prefixed directory like "_smoke_baseline_r1" fails the fullmatch against
    the exact "baseline_r<N>"/"joint_r<N>" pattern and is automatically excluded (no
    hardcoding involved). A directory with no results.csv yet (still running in the
    background) is silently skipped.
    """
    out: dict[str, list[dict]] = {"baseline": [], "joint": []}
    d = ABMCTS_DIR / workload
    if not d.exists():
        return out
    for sub in sorted(p for p in d.iterdir() if p.is_dir()):
        m = _ABMCTS_ARM_RE.fullmatch(sub.name)
        if not m:
            continue
        arm, repeat = m.group(1), int(m.group(2))
        result = _read_last_csv_row(sub / "results.csv")
        if not result:
            continue
        out[arm].append({
            "repeat": repeat, "dir": sub, "status": result.get("status", ""),
            "result": result, "energy": _read_last_csv_row(sub / "energy.csv"),
            "events": _read_jsonl(sub / "results.events.jsonl"),
            "proxy": proxy_stats(_read_jsonl(sub / "proxy_log.jsonl")),
        })
    return out


# ---------------------------------------------------------------------------
# AB-MCTS v2 (newer T3+T0 rerun) -- RAW/abmcts_probe_v2/<workload>/{baseline,joint}_r{N}/.
# Shares its file convention (results.csv/energy.csv/results.events.jsonl/
# proxy_log.jsonl) with v1 (abmcts_probe), and the arm names are already baseline/joint in
# both (unlike AFlow, whose arm vocabulary changed from baseline/cache to baseline/joint --
# AB-MCTS was already "joint" as far back as v1). The only addition is tool_events.jsonl
# (14 fields, see load_tool_events()), so load_abmcts_reps() could in principle be reused
# as-is (just pointed at a different directory) -- but parameterizing that function for
# both v1/v2 risks touching the existing behavior of the several other figures that already
# call it directly. For the same reason load_aflow_v2_rows() does not parameterize
# discover_rows() either, this gets its own parallel function instead.
# ---------------------------------------------------------------------------
ABMCTS_V2_DIR = RAW / "abmcts_probe_v2"


def load_abmcts_v2_reps(workload: str) -> dict[str, list[dict]]:
    """Exactly the same scan rule and return shape as load_abmcts_reps() (repeat/dir/
    status/result/energy/events/proxy) -- only looks at ABMCTS_V2_DIR, never touches the v1
    loader. A caller that needs tool_events.jsonl passes this rep's "dir" straight to
    load_tool_events() itself (not pre-read under its own key here -- the AFlow v2 side
    (load_aflow_v2_rows()) follows the same convention of leaving tool_events for the
    caller to read separately, to avoid unnecessary I/O for callers that don't need it).
    """
    out: dict[str, list[dict]] = {"baseline": [], "joint": []}
    d = ABMCTS_V2_DIR / workload
    if not d.exists():
        return out
    for sub in sorted(p for p in d.iterdir() if p.is_dir()):
        m = _ABMCTS_ARM_RE.fullmatch(sub.name)
        if not m:
            continue
        arm, repeat = m.group(1), int(m.group(2))
        result = _read_last_csv_row(sub / "results.csv")
        if not result:
            continue
        out[arm].append({
            "repeat": repeat, "dir": sub, "status": result.get("status", ""),
            "result": result, "energy": _read_last_csv_row(sub / "energy.csv"),
            "events": _read_jsonl(sub / "results.events.jsonl"),
            "proxy": proxy_stats(_read_jsonl(sub / "proxy_log.jsonl")),
        })
    return out


def abmcts_source_reps(workload: str) -> tuple[list[dict], list[dict], str]:
    """Same v1/v2 selection principle as aflow_source_rows() (unified into one shared
    decision function -- if two figures decided this independently they could each pick a
    different source): if v2 (the T3+T0 rerun) completed both baseline and joint with 2+
    ok reps each, prefer v2; otherwise fall back to v1 (abmcts_probe)'s baseline/joint.

    Returns: (baseline_ok, joint_ok, source_tag) -- source_tag=="abmcts_v2"/"abmcts_v1".
    The rep dict shape matches load_abmcts_reps()/load_abmcts_v2_reps() (repeat/dir/status/
    result/energy/events/proxy) -- caller code works unchanged whichever of v1/v2 gets
    selected.
    """
    v2 = load_abmcts_v2_reps(workload)
    v2_base = [r for r in v2["baseline"] if r["status"] == "ok"]
    v2_joint = [r for r in v2["joint"] if r["status"] == "ok"]
    if len(v2_base) >= 2 and len(v2_joint) >= 2:
        return v2_base, v2_joint, "abmcts_v2"
    v1 = load_abmcts_reps(workload)
    v1_base = [r for r in v1["baseline"] if r["status"] == "ok"]
    v1_joint = [r for r in v1["joint"] if r["status"] == "ok"]
    return v1_base, v1_joint, "abmcts_v1"


def abmcts_savings_reps(workload: str) -> tuple[list[dict], list[dict]]:
    """For the savings-% path specifically -- unlike abmcts_source_reps()'s v1-OR-v2
    "selection", this always "pools" v1 (abmcts_probe) and v2 (abmcts_probe_v2) together.
    Rationale: the v1/v2 joint arms use the identical technique (T3 P-Object memoize + T0
    response cache, treequest ABMCTSA -- run_abmcts_probe.py unmodified between them) and
    all v2 added was tool_events.jsonl instrumentation logging (the caching mechanism
    itself did not change) -- i.e. v1/v2 are not "different sources because it was rerun,"
    they are "repeated reps of the same experiment," so combining all 4 reps (v1's 2 + v2's
    2) is not double-counting, by the same principle as other figures' run1+run2 pooling.

    Simply concatenates the baseline_ok/joint_ok lists -- the rep dict shape matches
    load_abmcts_reps()/load_abmcts_v2_reps() (repeat/dir/status/result/energy/events/proxy)
    and each rep already carries its own "dir" (which campaign it came from is implicit in
    that path), so a caller's _pooled_proxy()/_pooled_proxy_run_local()/_mean()-style
    aggregation sums all 4 reps with no double-counting and no code changes needed.

    A caller that needs the enriched fields (verified/mismatch/digest -- v1's
    tool_events.jsonl does not have these fields at all) does not use this function -- it
    keeps calling v2-only (load_abmcts_v2_reps/abmcts_source_reps) directly so v1 is never
    mixed in (the savings path and the enriched-field path are deliberately kept as
    separate functions to avoid that mix-up). This function backs the AB-MCTS cell savings-
    rate/reuse-metric figures specifically.

    Returns: (baseline_ok, joint_ok) -- no source_tag (since this always pools, there is no
    "which one was selected" concept at all, unlike abmcts_source_reps()'s 3-tuple).
    """
    v1 = load_abmcts_reps(workload)
    v2 = load_abmcts_v2_reps(workload)
    baseline_ok = ([r for r in v1["baseline"] if r["status"] == "ok"]
                   + [r for r in v2["baseline"] if r["status"] == "ok"])
    joint_ok = ([r for r in v1["joint"] if r["status"] == "ok"]
                + [r for r in v2["joint"] if r["status"] == "ok"])
    return baseline_ok, joint_ok


# ---------------------------------------------------------------------------
# AFlow -- RAW/e10_aflow_t0/<Bench>/{baseline,cache}_r{N}/
# ---------------------------------------------------------------------------
AFLOW_DIR = RAW / "e10_aflow_t0"
# Directory spelling (TitleCase/all-caps) -> figstyle.py's canonical dataset id
# (BENCH_COLOR/DISPLAY_NAME lookup key). Order fixed to the hotpotqa/humaneval/math
# 3-benchmark order used elsewhere.
AFLOW_BENCH_TO_DATASET = {"HotpotQA": "hotpotqa", "HumanEval": "humaneval", "MATH": "math"}
AFLOW_BENCHES = list(AFLOW_BENCH_TO_DATASET)


def load_aflow_rows() -> list[dict]:
    """Calls analyze_aflow_run.discover_rows(), explicitly restricted to the 3
    AFLOW_BENCHES.

    Calling it with benches=None would also pick up an underscore-prefixed directory like
    "_falsepass_502_HumanEval" as its own "bench" (as-is, under that literal name) --
    discover_rows() only checks for baseline_r*/cache_r* arms underneath, it does not
    filter the top-level directory name itself. So benches is passed explicitly here to
    exclude that false-positive cell.
    """
    return _aflow_discover_rows(AFLOW_DIR, AFLOW_BENCHES)


# ---------------------------------------------------------------------------
# AFlow v2 (newer T3+T0 rerun, for the compiler-axis savings figures) --
# RAW/e10_aflow_v2/<Bench>/{baseline,joint}_r{N}/. Shares its file convention
# (config2.snapshot.yaml/DONE/energy.csv/proxy_log.jsonl/run.log/workflows/results.json)
# with v1 (e10_aflow_t0, T0-only), but the arm names are baseline/joint, not baseline/cache
# (confirmed directly from campaign.log: "[aflow][.][r.][joint] starting (T0=on
# p_object=memoize ...)" vs "[baseline] starting (T0=off p_object=observe ...)" -- joint =
# both T3 (P-Object memoize) and T0 response cache on, baseline = both off).
# analyze_aflow_run.py::discover_rows()'s regex is hardcoded to "(baseline|cache)_r(\d+)$",
# so it silently skips joint_r* directories -- for the same reason as load_abmcts_reps()
# (the column/arm vocabulary does not match the reused parser's hardcoding), this gets its
# own dedicated scanner. The row builder itself reuses analyze_aflow_run.build_row() as-is
# (not reimplemented) -- that function only takes bench/arm/repeat as arguments and has no
# logic that depends on the literal "baseline"/"cache" strings (checked directly -- the arm
# string is just carried through into the returned row).
# ---------------------------------------------------------------------------
AFLOW_V2_DIR = RAW / "e10_aflow_v2"
_AFLOW_V2_ARM_RE = re.compile(r"(baseline|joint)_r(\d+)")


def load_aflow_v2_rows() -> list[dict]:
    """Scans the baseline_r*/joint_r* directories under the 3 AFLOW_BENCHES and reads them
    with build_row() (same scan structure as discover_rows(), just handling the different
    arm vocabulary -- see the module-level comment above). The e10_aflow_v2 campaign was
    still live when this was written, so some bench/arm/repeat combinations may not exist
    yet -- only what exists is returned (nothing hardcoded); rebuilding automatically picks
    up any newly-arrived rep.
    """
    rows: list[dict] = []
    if not AFLOW_V2_DIR.exists():
        return rows
    for bench_dir in sorted(p for p in AFLOW_V2_DIR.iterdir() if p.is_dir()):
        if bench_dir.name not in AFLOW_BENCHES:
            continue
        for arm_dir in sorted(p for p in bench_dir.iterdir() if p.is_dir()):
            m = _AFLOW_V2_ARM_RE.fullmatch(arm_dir.name)
            if not m:
                continue
            rows.append(_aflow_build_row(arm_dir, bench_dir.name, m.group(1), int(m.group(2))))
    return rows


def aflow_source_rows(bench: str) -> tuple[list[dict], list[dict], str]:
    """One bench's (baseline_ok_rows, comparison_ok_rows, source_tag) -- if v2 (the T3+T0
    rerun) completed both baseline and joint with 2 ok (status_done) reps each, prefer v2;
    otherwise fall back to v1 (T0-only, e10_aflow_t0)'s baseline/cache. Shared by every
    figure that needs this choice (compiler-axis savings figures), since two figures
    deciding this independently risk picking different sources (e.g. the energy figure
    uses v2 while the time figure uses v1) -- so the decision is made in exactly one place
    (same "shared loader" principle as load_abmcts_reps()). Since e10_aflow_v2 was still
    live, this re-decides on every rebuild (nothing hardcoded -- at the time of writing
    HumanEval/MATH had completed v2 while HotpotQA only had baseline_r1 in progress and
    fell back to v1, but this function never assumes that specific state, it always scans
    and decides fresh).

    Returns: (baseline_ok, comparison_ok, source_tag) -- when source_tag=="aflow_v2",
    comparison_ok is the joint arm; when "aflow_t0", it is the cache arm.
    """
    v2_rows = [r for r in load_aflow_v2_rows() if r["bench"] == bench]
    v2_base = [r for r in v2_rows if r["arm"] == "baseline" and r["status_done"]]
    v2_joint = [r for r in v2_rows if r["arm"] == "joint" and r["status_done"]]
    if len(v2_base) >= 2 and len(v2_joint) >= 2:
        return v2_base, v2_joint, "aflow_v2"
    v1_rows = [r for r in load_aflow_rows() if r["bench"] == bench]
    v1_base = [r for r in v1_rows if r["arm"] == "baseline" and r["status_done"]]
    v1_cache = [r for r in v1_rows if r["arm"] == "cache" and r["status_done"]]
    return v1_base, v1_cache, "aflow_t0"


# ---------------------------------------------------------------------------
# LATS width sweep -- RAW/e10_width_sweep/n{2,8,10}/<cell>/{baseline,joint}_r{N}/.
# n=5 (the official default) was never rerun for this -- the existing e9_t0_matrix
# measurement is used as the anchor for it instead.
# ---------------------------------------------------------------------------
WIDTH_SWEEP_DIR = RAW / "e10_width_sweep"
WIDTHS_SWEPT = [2, 8, 10]
WIDTH_CELLS = ["lats_hotpotqa", "lats_humaneval", "lats_math"]
E9_MATRIX_CSV = RAW / "e9_t0_matrix" / "e9_matrix_summary.csv"


def load_width_rows(width: int) -> list[dict]:
    """Applies discover_matrix_rows() as-is to <WIDTH_SWEEP_DIR>/n<width> -- this tree has
    the same <cell>/<arm>_r{N} shape as e9_t0_matrix and the same agentbench_object_trace_v1
    results.csv schema, so that function fits unmodified. A prefixed directory like
    "_smoke_baseline_r1"/"_runaway_baseline_r1" is automatically filtered out by that
    function's own ARM_REPEAT_RE (a full match).
    """
    return discover_matrix_rows(WIDTH_SWEEP_DIR / f"n{width}")


def load_width5_anchor_rows() -> list[dict]:
    """n=5 (the official default) was not rerun for this sweep -- instead, this re-reads
    the already-frozen e9_t0_matrix/e9_matrix_summary.csv's lats_* baseline/joint rows
    as-is.
    """
    if not E9_MATRIX_CSV.exists():
        return []
    rows = list(csv.DictReader(E9_MATRIX_CSV.open(encoding="utf-8-sig")))  # BOM-tolerant, see _read_last_csv_row
    return [r for r in rows if r["cell"] in WIDTH_CELLS and r["arm"] in ("baseline", "joint")]
