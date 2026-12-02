#!/usr/bin/env python3
"""Offline tool-output reuse replay over fixed, strong-model trajectories (no GPU needed).

Goal: measure tool memoization's system effect **independent of any particular model's own
policy or trajectory divergence**. Replays a recorded trajectory's tool-call stream, in
order, through a memoization layer, and counts the executions / tool time / output bytes (a
proxy for network and API load) that turning on reuse would have avoided.

Three workloads:
  1. tau-bench historical -- 1,980 real trajectories from GPT-4o / Claude Sonnet 3.5 (strong
     models, original transcripts). The mock DB domain (airline/retail) is shared across
     models, so the tool layer can be shared even when the model differs (direct evidence of
     model-independence). No timestamps, though, so only call counts and bytes are available,
     not time saved.
  2. AgentBench HotpotQA LATS (Qwen3-14B) -- per-call measured elapsed_s for the search tool.
  3. AgentFlow -- measured ms from the E1 (7B planner) and E1c (Qwen3-14B planner) sweeps.

Honesty safeguards (tau):
  - **read/write tool classification**: writes (book_/update_/modify_/cancel_/exchange_/
    return_, etc.) are excluded from memoization, and a write bumps that trajectory's state
    epoch so later reads can no longer reuse a previous epoch's cache entries.
  - **cross-task sharing only at epoch 0**: every trajectory's mock DB starts in the same
    initial state, so only reads that happen before any write (epoch 0) are legal to share
    across trajectories.
  - 'think' is not a tool execution (no CPU/network cost), so it is excluded from the count.
  - A failed result (output starting with "Error") is never cached (same policy as the E1b
    memoize wrapper).

Two policies: same_task (reuse only within one task) / global (also allows cross-task
sharing, under the legality rule above).

Shared by every figure/table in this
repository that measures tool-call reuse (Fig. 5-7, 9, 10, 11, 12, 14, Table I, and the
single-trajectory-scope experiment), which is why it lives in experiments/common/ rather
than under one experiment group.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/
from common.paths import RAW, TEMP, THIRD_PARTY  # noqa: E402

# tau_probe.py imports the real tau_bench package at module level (chat_react_agent/
# envs.user/run, for its live-probe wiring) -- it must be importable before
# integration.tau_probe is, exactly like experiments/02_reuse_e2e/runtime_checks/
# tau_memo_epoch_check.py already does this.
_TAU_BENCH_ROOT = THIRD_PARTY / "tau-bench"
if str(_TAU_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_TAU_BENCH_ROOT))
from integration.tau_probe import TAU_WRITE_TOOLS  # noqa: E402  (single source of truth; see tau_probe.py)

TAU_DIR = THIRD_PARTY / "tau-bench" / "historical_trajectories"
# 18 run directories, named after the "agentbench_lats_14b" workload tag load_agentbench()
# below gives these events.
AGENTBENCH_GLOB = str(RAW / "agentbench_lats_14b" / "results_pobject_b2_14b_lats_*" / "observe" / "results.events.jsonl")
AGENTFLOW_E1_TRACE = RAW / "e1_agentflow_sweep" / "calls.jsonl"
AGENTFLOW_E1C_TRACE = RAW / "e1c_model_sensitivity" / "raw" / "calls.jsonl"
# Two mini-swe-agent SWE-bench Lite smoke-trace files (the same two paths as
# paper_figs/m1.py's SWE_TRACE_PATHS -- m1/m2 read them directly as raw dict events, while
# load_swe_bench_lite() below converts them to ToolEvent so they can run through replay(),
# hence the separate constant). Main run: 14 instances + 1 xarray rerun instance = 15 instances.
SWE_LITE_TRACE_PATHS = [
    RAW / "swe_track" / "swe_lite_smoke_20260715_235151" / "trace.events.jsonl",
    RAW / "swe_track" / "swe_lite_smoke_20260716_004806" / "trace.events.jsonl",
]

# tau-bench tool classification (from the full observed list of 26 tools -- any new tool not
# on this list is conservatively treated as a write).
TAU_READ_TOOLS = {
    "get_order_details", "get_user_details", "get_reservation_details", "get_product_details",
    "find_user_id_by_name_zip", "find_user_id_by_email", "search_direct_flight",
    "search_onestop_flight", "calculate", "list_all_product_types", "list_all_airports",
}
TAU_NOOP_TOOLS = {"think"}


def key_digest(parts: tuple) -> str:
    """Serializes a descriptor tuple and digests it with BLAKE2b-128.

    Matches the live runtime's (oit.runtime) own "serialize -> digest -> directory" key
    mechanism, rather than using the tuple directly as a Python dict key for convenience --
    the two are the same equivalence relation, so this does not change any result (checked
    with a diff-0 rebuild of every figure/table that depends on it).
    """
    return hashlib.blake2b(repr(parts).encode("utf-8"), digest_size=16).hexdigest()


@dataclass
class ToolEvent:
    workload: str
    task_scope: str      # the task boundary reuse distance is measured against (one run/trial)
    share_domain: str    # the largest scope the "global" policy may share within (tau: airline/retail)
    tool: str
    input_key: str
    output_bytes: int
    elapsed_ms: float | None
    success: bool
    is_read: bool        # whether this call is a memoization candidate
    is_write: bool       # whether this call bumps the state epoch
    task_pass: bool | None
    group_id: str = ""   # groups reruns (trial/seed) of the same "task", for hit breakdowns
    output_fp: str = ""  # output-content fingerprint, to verify a hit was "really" the same output


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def pair_tau_calls(traj_messages: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    """Pairs each assistant tool_call with its role=='tool' output message **by position
    (call order)**, not by tool_call_id.

    The sonnet transcripts all record tool_call_id as the literal string "0", so id-based
    matching would assign every call the trajectory's LAST output instead (silently
    corrupting 67% of trajectories). Trajectory messages preserve call order, so
    position-based pairing is correct here; this also asserts the tool name matches at each
    pair, so if this class of bug ever reappears it fails loudly instead of silently.
    """
    pairs: list[tuple[dict[str, Any], str]] = []
    pending: list[dict[str, Any]] = []
    for msg in traj_messages:
        if msg.get("role") == "assistant":
            pending.extend(msg.get("tool_calls") or [])
        elif msg.get("role") == "tool":
            if not pending:
                raise ValueError("tool output without a pending tool_call")
            call = pending.pop(0)
            call_name = call["function"]["name"]
            msg_name = msg.get("name")
            if msg_name is not None and msg_name != call_name:
                raise ValueError(f"tool name mismatch: call={call_name} output={msg_name}")
            pairs.append((call, str(msg.get("content") or "")))
    return pairs


def load_tau() -> list[ToolEvent]:
    events: list[ToolEvent] = []
    for path in sorted(TAU_DIR.glob("*.json")):
        domain = "airline" if "airline" in path.name else "retail"
        for traj_idx, traj in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            task_scope = f"tau::{path.stem}::{traj_idx}"
            group_id = f"tau::{domain}::{traj.get('task_id')}"  # same group for the same task even across different model source files
            task_pass = bool(traj.get("reward"))
            for call, output in pair_tau_calls(traj["traj"]):
                    name = call["function"]["name"]
                    if name in TAU_NOOP_TOOLS:
                        continue
                    try:
                        args = json.loads(call["function"]["arguments"])
                    except (json.JSONDecodeError, TypeError):
                        args = call["function"]["arguments"]
                    is_read = name in TAU_READ_TOOLS
                    events.append(
                        ToolEvent(
                            workload="tau_historical",
                            task_scope=task_scope,
                            share_domain=f"tau::{domain}",
                            tool=name,
                            input_key=canonical_json(args),
                            output_bytes=len(output.encode("utf-8")),
                            elapsed_ms=None,
                            success=not output.lstrip().lower().startswith("error"),
                            is_read=is_read,
                            is_write=not is_read,  # an unclassified new tool is conservatively treated as a write
                            task_pass=task_pass,
                            group_id=group_id,
                            # fingerprint after whitespace normalization -- catches real content
                            # differences, not serialization-format noise. Same blake2b-128
                            # convention as trace_utils/object_trace's output_digest; only used
                            # for equality checks, so this never changes a result.
                            output_fp=hashlib.blake2b(" ".join(output.split()).encode("utf-8"), digest_size=16).hexdigest(),
                        )
                    )
    return events


TAU_POLICY_LIFT_DIR = RAW / "tau_policy_lift"
ACTION_RE = None  # lazy compile


def parse_act_action(content: str) -> dict[str, Any] | None:
    """Parses the trailing `Action:\n{json}` block at the end of an Act/ReAct policy's
    assistant message."""
    marker = content.rfind("Action:")
    if marker < 0:
        return None
    payload = content[marker + len("Action:"):].strip()
    try:
        action = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if isinstance(action, dict) and "name" in action:
        return action
    return None


def select_latest_tau_policy_files() -> list[tuple[str, str, Path]]:
    # Reimplements the same rule as run_e2_reuse_opportunity_audit.py's own
    # select_latest_tau_policy_files(): keep only the file with the most records per
    # (model_dir, policy_dir) group (drops duplicates left by partial reruns).
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in sorted(TAU_POLICY_LIFT_DIR.glob("**/*.json")):
        model_dir = path.parent.parent.name if path.parent.name in {"simple", "advanced"} else ""
        policy_dir = path.parent.name
        groups.setdefault((model_dir, policy_dir), []).append(path)
    out = []
    for (model_dir, policy_dir), paths in groups.items():
        best = max(paths, key=lambda p: len(json.loads(p.read_text(encoding="utf-8"))))
        out.append((model_dir, policy_dir, best))
    return out


def load_tau_policy_lift() -> dict[str, list[ToolEvent]]:
    """Qwen3-8B/14B x Act/ReAct policy-lift trajectories -> per-(model, policy) event lists,
    for the model-independence breakdown.

    A tool call is the Action JSON at the end of an assistant message; its output is the very
    next `API output:` user message. The domain is read off the system prompt
    (retail/airline). group_id uses the same scheme as the historical loader
    (tau::{domain}::{task_id}), so task-duplication structure lines up the same way.
    """
    corpora: dict[str, list[ToolEvent]] = {}
    for model_dir, policy_dir, path in select_latest_tau_policy_files():
        model = "qwen3-14b" if "14B" in model_dir else "qwen3-8b" if "8B" in model_dir else model_dir
        policy = "act" if policy_dir == "simple" else "react" if policy_dir == "advanced" else policy_dir
        corpus = f"tau_pl_{model}_{policy}"
        events = corpora.setdefault(corpus, [])
        for traj_idx, traj in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            msgs = traj["traj"]
            system = str(msgs[0].get("content", "")) if msgs else ""
            domain = "airline" if "airline" in system.lower() else "retail"
            task_scope = f"{corpus}::{traj_idx}"
            group_id = f"tau::{domain}::{traj.get('task_id')}"
            task_pass = bool(traj.get("reward"))
            for idx, msg in enumerate(msgs):
                if msg.get("role") != "assistant":
                    continue
                action = parse_act_action(str(msg.get("content") or ""))
                if not action:
                    continue
                name = str(action["name"])
                if name in TAU_NOOP_TOOLS:
                    continue
                output = ""
                if idx + 1 < len(msgs):
                    nxt = str(msgs[idx + 1].get("content") or "")
                    if msgs[idx + 1].get("role") == "user" and nxt.startswith("API output:"):
                        output = nxt.removeprefix("API output:").lstrip()
                if not output:
                    continue  # e.g. "respond" -- not a tool execution
                is_read = name in TAU_READ_TOOLS
                events.append(
                    ToolEvent(
                        workload=corpus,
                        task_scope=task_scope,
                        share_domain=f"tau::{domain}",
                        tool=name,
                        input_key=canonical_json(action.get("arguments")),
                        output_bytes=len(output.encode("utf-8")),
                        elapsed_ms=None,
                        success=not output.lstrip().lower().startswith("error"),
                        is_read=is_read,
                        is_write=not is_read,
                        task_pass=task_pass,
                        group_id=group_id,
                        output_fp=hashlib.blake2b(" ".join(output.split()).encode("utf-8"), digest_size=16).hexdigest(),
                    )
                )
    return corpora


def load_tau_by_model() -> dict[str, list[ToolEvent]]:
    """Splits the historical trajectories into per-model (gpt-4o / sonnet) corpora, for the
    model-independence breakdown."""
    by_model: dict[str, list[ToolEvent]] = {}
    for ev in load_tau():
        model = "gpt-4o" if "gpt-4o" in ev.task_scope else "sonnet-3.5"
        by_model.setdefault(f"tau_hist_{model}", []).append(ev)
    return by_model


def load_agentbench() -> list[ToolEvent]:
    events: list[ToolEvent] = []
    for path in sorted(glob.glob(AGENTBENCH_GLOB)):
        run_dir = Path(path).parents[1].name
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") != "tool" or row.get("is_finish_or_reset"):
                continue
            # some trace versions have tool events with no sample_key -- fall back to question_digest
            sample = row.get("sample_key") or row.get("question_digest") or "unknown"
            events.append(
                ToolEvent(
                    workload="agentbench_lats_14b",
                    task_scope=f"ab::{run_dir}::{sample}",
                    share_domain="ab::hotpotqa",
                    tool=str(row.get("name", "search")),
                    input_key=str(row["input_digest"]),
                    output_bytes=int(row.get("output_bytes") or 0),
                    elapsed_ms=float(row.get("elapsed_s") or 0.0) * 1000.0,
                    success=True,  # the trace carries no success flag -- assumed all-success (documented as a limitation)
                    is_read=True,
                    is_write=False,
                    task_pass=None,
                    group_id=f"ab::{sample}",  # different-seed runs of the same HotpotQA question share a group
                    output_fp=str(row.get("output_digest", "")),
                )
            )
    return events


def load_swe_bench_lite() -> list[ToolEvent]:
    """mini-swe-agent SWE-bench Lite smoke traces (recorded by swe/object_trace.py, same
    agentbench_object_trace_v1 schema as load_agentbench() -- field names match 1:1) ->
    ToolEvent. Lets the "verified reuse %" figure add a mini-SWE group; ToolEvent/replay()/
    summarize() themselves are reused unmodified (they hold the actual reuse-accounting logic).

    Differences from load_agentbench() (all because of choices hardcoded for the AgentBench
    case, not because the SWE schema itself differs):
      - task_scope: load_agentbench() uses run_dir (the glob's parent), but the two
        SWE_LITE_TRACE_PATHS files share the same grandparent (swe_track), so that scheme
        would collide -- this uses agent_key directly instead, which is also the natural task
        boundary (one instance == one SWE-bench episode).
      - share_domain: load_agentbench() hardcodes "ab::hotpotqa" (harmless to replay() since
        it is just a constant, but a mislabel) -- this uses "swe::lite" so the "global" policy
        actually tests pool-wide (cross-instance, cross-repo) reuse.
      - success: load_agentbench() is unconditionally True ("the trace carries no success
        flag -- assumed all-success", documented as a limitation). The SWE traces do carry a
        real returncode/exception_info, and using that signal is more accurate than ignoring
        it just to match the other loader.

    Safety caveat that any consumer of this loader must carry into its figure's caption:
    mini-swe-agent has exactly one tool (bash), so this trace has no read/write distinction to
    begin with -- every event below is filled in as is_read=True, is_write=False. In reality
    some of those bash calls do mutate files (sed -i, git apply, ...). With is_write always
    False, replay()'s epoch mechanism never advances, so "invalidate the cache after a write"
    never triggers. The verified_reuse_pct this loader produces is therefore an **upper
    bound** on naive same-command-same-output opportunity, not a value that has been verified
    safe once filesystem mutation is accounted for.
    """
    events: list[ToolEvent] = []
    for path in SWE_LITE_TRACE_PATHS:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") != "tool" or row.get("is_finish_or_reset"):
                continue
            agent_key = row["agent_key"]
            ok = (row.get("returncode") == 0) and not row.get("exception_info")
            events.append(
                ToolEvent(
                    workload="swe_bench_lite_minisweagent",
                    task_scope=agent_key,
                    share_domain="swe::lite",
                    tool=str(row.get("name", "bash")),
                    input_key=str(row["input_digest"]),
                    output_bytes=int(row.get("output_bytes") or 0),
                    elapsed_ms=float(row.get("elapsed_s") or 0.0) * 1000.0,
                    success=ok,
                    is_read=True,
                    is_write=False,
                    task_pass=None,
                    group_id=agent_key,  # one task per instance, so this equals task_scope
                    output_fp=str(row.get("output_digest", "")),
                )
            )
    return events


def load_agentflow(trace: Path, workload: str, scores_csv: Path | None, variant: str | None) -> list[ToolEvent]:
    passes: dict[tuple[str, int], bool] = {}
    if scores_csv and scores_csv.exists():
        for row in csv.DictReader(scores_csv.open(encoding="utf-8")):
            if variant and row["variant"] != variant:
                continue
            passes[(row["benchmark"], int(row["task_index"]))] = row["task_pass"] == "1"
    events: list[ToolEvent] = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event_type") != "tool_call":
            continue
        if row.get("memo_hit"):
            continue  # guards against the E1b memoize arm (never set in an observe-only trace)
        bench = str(row["benchmark"])
        idx = int(row["task_index"])
        events.append(
            ToolEvent(
                workload=workload,
                task_scope=f"af::{bench}::{idx}",
                share_domain=f"af::{bench}",
                tool=str(row["tool_name"]),
                input_key=str(row["input_digest"]),
                output_bytes=int(row.get("output_bytes") or 0),
                elapsed_ms=float(row["tool_elapsed_ms"]),
                success=bool(int(row["tool_success"])),
                is_read=True,
                is_write=False,
                task_pass=passes.get((bench, idx)),
                group_id=f"af::{bench}::{idx}",
                output_fp=str(row.get("output_digest", "")),
            )
        )
    return events


@dataclass
class ReplayStats:
    calls: int = 0
    read_calls: int = 0
    hits: int = 0                 # the input key was already in the cache (naive memoization would have answered)
    verified_hits: int = 0        # of those, the recorded output actually matched the cached content -> counted as savings
    mismatch_hits: int = 0        # output differed -> naive memoization would have served stale data
    cross_task_hits: int = 0      # verified hits that came from a different run
    cross_retrial_hits: int = 0   # verified, shared between reruns/seeds of the same task (group_id)
    cross_group_hits: int = 0     # verified, shared between genuinely different tasks
    cross_group_bytes: int = 0
    avoided_bytes: int = 0        # verified hits only
    avoided_ms: float = 0.0
    total_bytes: int = 0
    total_ms: float = 0.0
    timed_calls: int = 0


def replay(events: Iterable[ToolEvent], policy: str) -> ReplayStats:
    """policy: 'same_task' | 'global'. Events replay in their original recorded order.

    Savings (avoided_*) are only credited for hits whose output content was **verified**
    identical. A same-input call whose recorded output differed (mismatch) -- from an
    environment snapshot/version difference or nondeterminism -- is counted separately, as a
    case where naive memoization would have returned stale data.
    """
    stats = ReplayStats()
    epoch: dict[str, int] = defaultdict(int)                  # task_scope -> state epoch
    cache: dict[str, tuple[str, str, str]] = {}               # key_digest -> (task_scope, group_id, output_fp)
    for ev in events:
        stats.calls += 1
        stats.total_bytes += ev.output_bytes
        if ev.elapsed_ms is not None:
            stats.total_ms += ev.elapsed_ms
            stats.timed_calls += 1
        if ev.is_write:
            epoch[ev.task_scope] += 1
            continue
        if not ev.is_read:
            continue
        stats.read_calls += 1
        e = epoch[ev.task_scope]
        keys: list[str] = [key_digest(("task", ev.task_scope, ev.tool, ev.input_key, e))]
        if policy == "global" and e == 0:
            # only reads from before any write (epoch 0) are legal to share domain-wide
            keys.append(key_digest(("domain", ev.share_domain, ev.tool, ev.input_key, 0)))
        provider = None
        for key in keys:
            if key in cache:
                provider = cache[key]
                break
        if provider is not None:
            provider_scope, provider_group, provider_fp = provider
            stats.hits += 1
            if provider_fp != ev.output_fp:
                stats.mismatch_hits += 1
                continue  # not a saving -- naive memoization would have been wrong here
            stats.verified_hits += 1
            if provider_scope != ev.task_scope:
                stats.cross_task_hits += 1
                if provider_group == ev.group_id:
                    stats.cross_retrial_hits += 1
                else:
                    stats.cross_group_hits += 1
                    stats.cross_group_bytes += ev.output_bytes
            stats.avoided_bytes += ev.output_bytes
            if ev.elapsed_ms is not None:
                stats.avoided_ms += ev.elapsed_ms
            continue
        if ev.success:
            for key in keys:
                cache[key] = (ev.task_scope, ev.group_id, ev.output_fp)
    return stats


def summarize(name: str, events: list[ToolEvent], subset: str) -> list[dict[str, Any]]:
    rows = []
    for policy in ("same_task", "global"):
        s = replay(events, policy)
        rows.append(
            {
                "workload": name,
                "subset": subset,
                "policy": policy,
                "tool_calls": s.calls,
                "read_calls": s.read_calls,
                "hits": s.hits,
                "verified_hits": s.verified_hits,
                "mismatch_hits": s.mismatch_hits,
                "verified_hit_pct_of_reads": round(100.0 * s.verified_hits / s.read_calls, 2)
                if s.read_calls
                else 0.0,
                "cross_task_hits": s.cross_task_hits,
                "cross_retrial_hits": s.cross_retrial_hits,
                "cross_group_hits": s.cross_group_hits,
                "cross_group_bytes_pct": round(100.0 * s.cross_group_bytes / s.total_bytes, 2)
                if s.total_bytes
                else 0.0,
                "avoided_output_bytes": s.avoided_bytes,
                "avoided_bytes_pct": round(100.0 * s.avoided_bytes / s.total_bytes, 2) if s.total_bytes else 0.0,
                "avoided_tool_ms": round(s.avoided_ms, 1),
                "avoided_ms_pct": round(100.0 * s.avoided_ms / s.total_ms, 2) if s.total_ms else 0.0,
                "timed_calls": s.timed_calls,
            }
        )
    return rows


def main() -> None:
    # Not one of this repository's named figure/table outputs (those import this module's
    # functions directly) -- this CLI is kept only as a standalone diagnostic, so it writes
    # under TEMP rather than under results/processed/.
    default_out = TEMP / "tool_reuse_replay"
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-csv", type=Path, default=default_out / "replay_summary.csv")
    parser.add_argument(
        "--per-model-csv",
        type=Path,
        default=default_out / "model_independence.csv",
        help="per-(model, policy) tau corpus reuse rate, for the model-independence breakdown",
    )
    args = parser.parse_args()

    workloads: list[tuple[str, list[ToolEvent]]] = [
        ("tau_historical", load_tau()),
        ("agentbench_lats_14b", load_agentbench()),
        (
            "agentflow_7b_planner",
            load_agentflow(
                AGENTFLOW_E1_TRACE,
                "agentflow_7b_planner",
                RAW / "e1b_memoization" / "scores_e1_sweep.csv",
                "AgentFlowOfficialQwen25",
            ),
        ),
        (
            "agentflow_14b_planner",
            load_agentflow(
                AGENTFLOW_E1C_TRACE,
                "agentflow_14b_planner",
                RAW / "e1c_model_sensitivity" / "scores_e1c.csv",
                "observe_qwen3_14b",
            ),
        ),
    ]

    all_rows: list[dict[str, Any]] = []
    for name, events in workloads:
        all_rows += summarize(name, events, "all")
        passing = [e for e in events if e.task_pass]
        if passing:
            pass_tasks = {e.task_scope for e in passing}
            all_rows += summarize(name, [e for e in events if e.task_scope in pass_tasks], "pass_only")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Model-independence breakdown: replay each per-(model, policy) tau corpus
    # independently. Trials per task vary across corpora (4-8 vs 1-2), which makes the raw
    # hit% depend on sample structure -- also report a normalized subset (subset=one_trial)
    # that keeps only each task's first trial.
    def one_trial_subset(events: list[ToolEvent]) -> list[ToolEvent]:
        first_scope: dict[str, str] = {}
        for ev in events:
            first_scope.setdefault(ev.group_id, ev.task_scope)
        return [ev for ev in events if first_scope[ev.group_id] == ev.task_scope]

    per_model_rows: list[dict[str, Any]] = []
    per_model_corpora = {**load_tau_by_model(), **load_tau_policy_lift()}
    for corpus, events in sorted(per_model_corpora.items()):
        per_model_rows += summarize(corpus, events, "all")
        per_model_rows += summarize(corpus, one_trial_subset(events), "one_trial")
    args.per_model_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.per_model_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_model_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_model_rows)
    print("--- per-model (model-independence) ---")
    for row in per_model_rows:
        if row["policy"] != "global":
            continue
        print(
            f"{row['workload']:28s} reads={row['read_calls']:6d} "
            f"verified={row['verified_hits']:5d} ({row['verified_hit_pct_of_reads']:5.1f}%) "
            f"mismatch={row['mismatch_hits']:4d} bytes_saved={row['avoided_bytes_pct']:5.1f}%"
        )

    for row in all_rows:
        print(
            f"{row['workload']:22s} {row['subset']:9s} {row['policy']:9s} "
            f"reads={row['read_calls']:6d} verified={row['verified_hits']:5d} ({row['verified_hit_pct_of_reads']:5.1f}%) "
            f"mismatch={row['mismatch_hits']:5d} retrial={row['cross_retrial_hits']:5d} xgroup={row['cross_group_hits']:5d} "
            f"bytes_saved={row['avoided_bytes_pct']:5.1f}% (xgroup {row['cross_group_bytes_pct']:4.1f}%) "
            f"ms_saved={row['avoided_ms_pct']:5.1f}%"
        )


if __name__ == "__main__":
    main()
