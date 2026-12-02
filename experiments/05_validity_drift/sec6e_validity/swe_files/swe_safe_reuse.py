#!/usr/bin/env python3
"""What a SAFE TwinHash policy actually saves on mini-SWE.

Context: an argument-only reuse figure reports a 25.8% tool-layer time/energy
reduction for mini-SWE (mini-swe-agent, 15 SWE-bench Lite instances, tool = bash),
hardcoded in paper_figs/build_layer_saving_tables.py (~line 458) with the
note "offline replay: served-hit tool time / total tool time (swe_track)" / "upper
bound: bash mutates state, hits unverified in live run". This script (read-only against
everything except its own outputs) reproduces that number, shows exactly which replay
call produces it, and computes what a *safe, deployable* policy would actually get.

How 25.8 was derived (Part U below): common.tool_reuse_replay.load_swe_bench_lite()
loads every bash call from the two trace files with is_read=True, is_write=False for
ALL of them (mini-swe-agent has one tool -- bash -- so the loader cannot tell reads from
writes; see that function's own docstring). Feeding that into replay(events,
"same_task") gives avoided_ms/total_ms = 164996.6/640135.6 = 25.78% -> rounds to 25.8,
an EXACT reproduction (also cited verbatim in the motivation text,
"695/2285 hits, 25.8% tool time, 8.9% bytes"). policy="global" gives byte-identical
avoided_ms/avoided_bytes (the 126 extra cross-repo hits it finds are ALL fingerprint
mismatches, so they add zero to the numerator) -- see row2_swe_scope.json evidence,
reproduced independently below.

The catch: replay()'s avoided_ms/avoided_bytes only accumulate on VERIFIED hits (output
fingerprint matches what was actually recorded at that point -- see replay()'s
docstring). That means the number the paper calls an "upper bound... hits unverified in
live run" is, by construction, already conditioned on a fingerprint match -- i.e. it is
exactly this script's V (oracle), not a naive "serve on key match, correctness be
damned" figure. A live cache cannot apply that condition (it would need to already know
the future output to decide whether to trust the past one), which is the real sense in
which 25.8/30.4% is an
upper bound: it assumes an oracle that only serves when it happens to be right, not a
policy any deployable system could implement. There is no separate, lower "naive/unsafe"
number anywhere in this codebase that produced Fig. 11 -- U and V collapse to the same
25.8% here.

Five policies, per SWE-bench instance and pooled (same shape as x2_row2_swe_scope.py /
row1_determinism.py, which this cross-checks):
  U       reproduction of the paper's number: load_swe_bench_lite() (is_write=False
          throughout) + replay(events, "same_task"). = V (see above).
  V       oracle ceiling: only fingerprint-verified hits count as "saved". Not
          deployable (needs the future output to know it's safe) -- identical formula
          to U in this codebase, reported separately because the task defines them
          separately.
  P       profiling-based SafeTools (paper's design: a tool whose repeated keys ever
          produced two different fingerprints anywhere is excluded wholesale). bash's
          same-instance repeats alone disagree 79/774 times (more cross-repo, 205/900
          globally) -- mismatch_hits > 0 -- so bash never enters the allowlist. Expected
          and confirmed: 0% served, 0% time saved, by construction. Cross-checked
          against the independently-computed sec6e_guard_ablation/evidence/
          row1_determinism_summary.json ("bash", "SWE-bench Lite", 205 mismatch / 900
          hits, class "Stateful / mutating", excluded from safetools_by_profiling).
  R       deployable command-level rule: classify each bash command (full, untruncated
          text recovered from the run's *.traj.json, cross-checked against the trace's
          input_digest -- see load_full_commands()) as read-only or mutating using a
          conservative, quote-aware shell classifier (classify_command() below).
          Mutating commands bump a per-instance state epoch; only read-only commands are
          cacheable, keyed by (instance=task_scope, tool="bash", input_digest, epoch) --
          i.e. replay(events, "same_task") again, just with real is_read/is_write instead
          of the blanket True/False the paper's loader uses.
  R_plus  R, except python/python3/pytest runs (reproduce/test scripts) are treated as
          non-mutating-but-non-cacheable: they neither serve from cache nor bump the
          epoch. Reported as a separate, explicitly-justified row rather than folded into
          R -- justification: these scripts read the checkout but their *purpose* is to
          observe a moving target (has the bug been fixed yet), so serving a stale
          answer would be exactly the failure mode being screened for; but they also
          don't reliably mutate tracked files (many just import and print), so bumping
          the epoch on every one is the pessimistic assumption R makes, and R_plus tests
          how much that assumption alone is costing.

Inputs (read-only):
  RAW/swe_track/swe_lite_smoke_20260715_235151/trace.events.jsonl
  RAW/swe_track/swe_lite_smoke_20260716_004806/trace.events.jsonl
  RAW/swe_track/swe_lite_smoke_*/trajectories/*.traj.json  (full command text)
  experiments/common/tool_reuse_replay.py  (load_swe_bench_lite, replay, key_digest,
    ToolEvent -- imported, never modified)
  RAW/figs_paper/data/m1_tool_llm_share.csv  (bash share of end-to-end time,
    Fig. 3/Amdahl's 20.9%, for the end-to-end contribution line)

Outputs (this script only writes here):
  PROCESSED/sec6e_validity/swe_files/swe_safe_reuse.csv       policy x {instance, pooled} rows
  PROCESSED/sec6e_validity/swe_files/command_classes.csv      every distinct command text seen,
                                                               its class, and how often it ran
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

from common.tool_reuse_replay import (  # noqa: E402
    SWE_LITE_TRACE_PATHS,
    ToolEvent,
    load_swe_bench_lite,
    replay,
)

OUT = PROCESSED / "sec6e_validity" / "swe_files"
TRAJ_DIRS = [p.parent / "trajectories" for p in SWE_LITE_TRACE_PATHS]
M1_CSV = RAW / "figs_paper" / "data" / "m1_tool_llm_share.csv"
R1_EVIDENCE = PROCESSED / "sec6e_guard_ablation" / "evidence" / "row1_determinism_summary.json"


def repo_of(agent_key: str) -> str:
    """minisweagent_django__django-10914 -> django__django (x2_row2_swe_scope.py convention)."""
    inst = agent_key.removeprefix("minisweagent_")
    return inst.rsplit("-", 1)[0]


# --------------------------------------------------------------------------------------
# Recover the FULL (untruncated) command text for every trace event.
#
# trace.events.jsonl's input_preview is whitespace-collapsed and cut to 160 chars
# (integration/swe/object_trace.py::digest_summary: `compact[:160]`) -- 256 of the
# 2285 calls (11%) have a longer real command, and classification needs to see the whole
# thing (a redirect or heredoc marker past char 160 would otherwise be invisible). The
# *.traj.json files hold the un-truncated command in each assistant tool_call's
# arguments. We pair them to trace events positionally within each instance (mini-
# swe-agent runs one bash call at a time, in order) and verify every pairing by
# recomputing blake2b16 over the recovered text and checking it equals the trace's own
# input_digest (same digest convention as object_trace.py) -- so a silent misalignment
# cannot pass unnoticed. On this dataset every one of the 2285 trace events gets a
# digest-verified match (5 of 15 trajectories have one extra trailing command with no
# trace event -- e.g. a step after the last logged tool call -- which zip() just leaves
# unpaired; it never causes a wrong pairing for an event that *does* exist).
# --------------------------------------------------------------------------------------
def load_full_commands() -> dict[str, str]:
    import hashlib

    trace_by_inst: dict[str, list[dict]] = {}
    for p in SWE_LITE_TRACE_PATHS:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("kind") != "tool" or r.get("is_finish_or_reset"):
                continue
            trace_by_inst.setdefault(r["agent_key"], []).append(r)

    by_digest: dict[str, str] = {}
    verified = 0
    mismatched: list[str] = []
    for td in TRAJ_DIRS:
        for tf in sorted(td.glob("*.traj.json")):
            inst = "minisweagent_" + tf.name[: -len(".traj.json")]
            data = json.loads(tf.read_text(encoding="utf-8"))
            cmds: list[str] = []
            for msg in data["messages"]:
                if msg.get("role") != "assistant":
                    continue
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    if fn.get("name") != "bash":
                        continue
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    cmds.append(args.get("command", ""))
            for cmd, ev in zip(cmds, trace_by_inst.get(inst, [])):
                dg = hashlib.blake2b(cmd.encode("utf-8", errors="replace"), digest_size=16).hexdigest()
                if dg == ev["input_digest"]:
                    by_digest[ev["input_digest"]] = cmd
                    verified += 1
                else:
                    mismatched.append(f"{inst}:{ev.get('event_id')}")
    total_events = sum(len(v) for v in trace_by_inst.values())
    print(f"load_full_commands(): {verified}/{total_events} trace events matched to full "
          f"trajectory text (digest-verified); {len(mismatched)} mismatches "
          f"{mismatched[:5]}")
    return by_digest


# --------------------------------------------------------------------------------------
# Conservative, quote-aware bash command classifier.
#
# Everything not explicitly recognized as read-only defaults to MUTATING (per the task
# spec: "unknown commands" are mutating). Quote-masking exists so a shell metacharacter
# that only appears *inside* a quoted argument (e.g. grep -l 'pairplot\|hue_order', or
# grep '>') is not mistaken for real shell structure.
# --------------------------------------------------------------------------------------
FIND_MUTATING_FLAGS = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprintf", "-fls"}
GIT_READONLY_SUBCOMMANDS = {"status", "diff", "log", "show", "grep"}
READ_ONLY_PLAIN = {"cat", "head", "tail", "nl", "wc", "ls", "diff"}
READ_ONLY_GREP = {"grep", "rg", "egrep", "fgrep"}
# Explicit mutating buckets, purely for a more readable class label in command_classes.csv
# (an *un*listed command is still caught -- and still correctly classified mutating -- by
# the final "unknown:<cmd>" fallback; listing these just names the reason instead of
# calling e.g. rm "unknown").
MUTATING_NAMED = {
    "echo": "echo/printf write", "printf": "echo/printf write",
    "rm": "rm/mv/cp/mkdir/touch", "mv": "rm/mv/cp/mkdir/touch", "cp": "rm/mv/cp/mkdir/touch",
    "mkdir": "rm/mv/cp/mkdir/touch", "touch": "rm/mv/cp/mkdir/touch",
    "pip": "pip install", "pip3": "pip install",
    "python": "python/pytest run", "python3": "python/pytest run",
    "pytest": "python/pytest run", "py.test": "python/pytest run",
    "chmod": "chmod/chown/dd/truncate", "chown": "chmod/chown/dd/truncate",
    "dd": "chmod/chown/dd/truncate", "truncate": "chmod/chown/dd/truncate",
    "xargs": "xargs (unbounded downstream command)",
    "sudo": "sudo (unbounded)", "nano": "interactive editor", "vi": "interactive editor",
    "vim": "interactive editor", "emacs": "interactive editor",
    "cd": "cd (changes relative-path context for later commands)",
    "export": "shell-state builtin", "source": "shell-state builtin",
}
# Command names whose classification depends on where they were run from within a policy
# ("R" vs "R_plus") -- handled by the caller, not this function.
TEST_RUN_NAMES = {"python", "python3", "pytest", "py.test"}

_REDIR_RE = re.compile(r"&>>|>>|&>|<<|<\(|>\(|>")


def mask_quotes(s: str) -> str:
    """Replace the *contents* of quoted regions with 'x' (same length, same quote
    delimiters) so a metacharacter inside a quoted string is never mistaken for real
    shell structure. An escaping backslash outside quotes also neutralizes the char it
    escapes, for the same reason."""
    out = list(s)
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n:
            out[i + 1] = "x"
            i += 2
            continue
        if c == "'":
            j = i + 1
            while j < n and s[j] != "'":
                out[j] = "x"
                j += 1
            i = j + 1
            continue
        if c == '"':
            j = i + 1
            while j < n and s[j] != '"':
                if s[j] == "\\" and j + 1 < n:
                    out[j] = out[j + 1] = "x"
                    j += 2
                    continue
                out[j] = "x"
                j += 1
            i = j + 1
            continue
        i += 1
    return "".join(out)


def top_level_split(s: str, pattern: re.Pattern) -> list[str]:
    """Split s at occurrences of `pattern` found OUTSIDE any quoting (matched against
    mask_quotes(s), sliced back onto the original -- masking never changes length)."""
    masked = mask_quotes(s)
    parts, last = [], 0
    for m in pattern.finditer(masked):
        parts.append(s[last:m.start()])
        last = m.end()
    parts.append(s[last:])
    return parts


STATEMENT_SEP = re.compile(r"\|\||&&|;|\n")
PIPE_SEP = re.compile(r"\|")


def classify_stage(stage: str) -> tuple[bool, str]:
    """One pipeline stage (no top-level ; && || | left, may still redirect)."""
    masked = mask_quotes(stage)
    if _REDIR_RE.search(masked):
        return False, "redirection"
    mtoks = masked.strip().split()
    if not mtoks:
        return True, "empty"
    cmd = mtoks[0].rsplit("/", 1)[-1]

    if cmd in READ_ONLY_PLAIN:
        return True, f"read:{cmd}"
    if cmd in READ_ONLY_GREP:
        return True, f"read:{cmd}"
    if cmd == "find":
        if any(t in FIND_MUTATING_FLAGS for t in mtoks[1:]):
            return False, "find -exec/-delete/-fprint"
        return True, "read:find"
    if cmd == "sed":
        has_i = any(t.startswith("-") and not t.startswith("--") and "i" in t[1:] for t in mtoks[1:]) or \
            any(t.startswith("--in-place") for t in mtoks[1:])
        has_n = any(t.startswith("-") and not t.startswith("--") and "n" in t[1:] for t in mtoks[1:]) or \
            any(t in ("--quiet", "--silent") for t in mtoks[1:])
        if has_i:
            return False, "sed -i"
        if not has_n:
            # sed without -i never writes the file either way (stdout only) -- this is
            # stricter than strictly necessary, matching the literal example
            # ("sed -n without -i"); on this dataset every real non--i sed already uses
            # -n, so the stricter rule costs nothing here.
            return False, "sed w/o -n (conservative; -i absent but not proven read-only)"
        return True, "read:sed -n"
    if cmd == "awk":
        # awk's *program* text can itself contain a `print > "file"` redirect, which is
        # invisible to the shell-level redirection scan above (it's inside quotes, by
        # design so a real search pattern like grep '>' isn't misflagged) -- awk is the
        # one whitelisted command whose quoted argument IS executable, so check the raw,
        # unmasked stage for a literal '>' too. Unexercised in this corpus (no awk calls).
        if ">" in stage:
            return False, "awk with '>' in program text"
        return True, "read:awk"
    if cmd == "git":
        sub = mtoks[1] if len(mtoks) > 1 else ""
        if sub in GIT_READONLY_SUBCOMMANDS:
            return True, f"read:git {sub}"
        return False, f"git {sub or '(no subcommand)'}"
    if cmd in MUTATING_NAMED:
        return False, MUTATING_NAMED[cmd]
    return False, f"unknown:{cmd}"


def classify_command(cmd_text: str) -> tuple[bool, str]:
    """Whole command -> (is_read_only, reason). A heredoc is rejected outright (its body
    can span statement/pipe boundaries and is never worth treating as read-only here)."""
    if not cmd_text.strip():
        return False, "empty-command"
    if "<<" in mask_quotes(cmd_text):
        return False, "heredoc"
    reasons: list[str] = []
    for stmt in top_level_split(cmd_text, STATEMENT_SEP):
        for stage in top_level_split(stmt, PIPE_SEP):
            if not stage.strip():
                continue
            ok, reason = classify_stage(stage)
            reasons.append(reason)
            if not ok:
                return False, reason
    if not reasons:
        return False, "empty-command"
    dedup = list(dict.fromkeys(reasons))
    return True, "+".join(dedup)


def normalize(text: str) -> str:
    """Same whitespace-collapse convention as object_trace.py's preview (`compact`), just
    not truncated -- used for human-readable grouping/classification, never for the cache
    key itself (the key stays the trace's own exact-text input_digest, unchanged)."""
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------------------
# R / R_plus: build ToolEvents with real is_read/is_write from the classifier, then reuse
# replay() (imported, unmodified) exactly as the paper's own loaders do.
# --------------------------------------------------------------------------------------
def load_classified(full_by_digest: dict[str, str], r_plus: bool) -> tuple[list[ToolEvent], int]:
    events: list[ToolEvent] = []
    fallback_n = 0
    for path in SWE_LITE_TRACE_PATHS:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("kind") != "tool" or row.get("is_finish_or_reset"):
                continue
            agent_key = row["agent_key"]
            ok = (row.get("returncode") == 0) and not row.get("exception_info")
            digest = str(row["input_digest"])
            full_text = full_by_digest.get(digest)
            if full_text is not None:
                is_ro, reason = classify_command(normalize(full_text))
            else:
                # Could not recover/verify the untruncated text -- maximally conservative:
                # never read-only, always bumps the epoch. Expected count: 0 (see
                # load_full_commands() print).
                fallback_n += 1
                is_ro, reason = False, "unverifiable-fulltext"
            is_read, is_write = is_ro, not is_ro
            if r_plus and not is_ro and reason == "python/pytest run":
                is_read, is_write = False, False  # non-cacheable, but does not bump epoch
            events.append(
                ToolEvent(
                    workload="swe_bench_lite_minisweagent",
                    task_scope=agent_key,
                    share_domain="swe::lite",
                    tool="bash",
                    input_key=digest,
                    output_bytes=int(row.get("output_bytes") or 0),
                    elapsed_ms=float(row.get("elapsed_s") or 0.0) * 1000.0,
                    success=ok,
                    is_read=is_read,
                    is_write=is_write,
                    task_pass=None,
                    group_id=agent_key,
                    output_fp=str(row.get("output_digest", "")),
                )
            )
    return events, fallback_n


# --------------------------------------------------------------------------------------
# Assemble the report rows.
# --------------------------------------------------------------------------------------
def stats_row(policy: str, scope: str, instance: str, repo: str, s, note: str) -> dict:
    return {
        "policy": policy, "scope": scope, "instance": instance, "repo": repo,
        "total_calls": s.calls, "read_calls": s.read_calls,
        "served_hits": s.hits, "verified_hits": s.verified_hits, "unsafe_serves": s.mismatch_hits,
        "served_pct_of_reads": round(100 * s.hits / s.read_calls, 2) if s.read_calls else 0.0,
        "verified_pct_of_reads": round(100 * s.verified_hits / s.read_calls, 2) if s.read_calls else 0.0,
        "total_tool_ms": round(s.total_ms, 1), "avoided_tool_ms": round(s.avoided_ms, 1),
        "time_saved_pct": round(100 * s.avoided_ms / s.total_ms, 2) if s.total_ms else 0.0,
        "total_bytes": s.total_bytes, "avoided_bytes": s.avoided_bytes,
        "bytes_saved_pct": round(100 * s.avoided_bytes / s.total_bytes, 2) if s.total_bytes else 0.0,
        "note": note,
    }


def zero_row(policy: str, scope: str, instance: str, repo: str, total_calls: int,
             total_ms: float, total_bytes: int, note: str) -> dict:
    return {
        "policy": policy, "scope": scope, "instance": instance, "repo": repo,
        "total_calls": total_calls, "read_calls": total_calls,
        "served_hits": 0, "verified_hits": 0, "unsafe_serves": 0,
        "served_pct_of_reads": 0.0, "verified_pct_of_reads": 0.0,
        "total_tool_ms": round(total_ms, 1), "avoided_tool_ms": 0.0, "time_saved_pct": 0.0,
        "total_bytes": total_bytes, "avoided_bytes": 0, "bytes_saved_pct": 0.0,
        "note": note,
    }


def find_unsafe_serves(events: list[ToolEvent], full_by_digest: dict[str, str]) -> list[dict]:
    """Mirrors replay()'s same_task cache mechanism (using the imported key_digest) to
    name the offending (instance, command) for every mismatch hit -- replay() itself
    only returns aggregate counts (ReplayStats), not per-event detail."""
    from common.tool_reuse_replay import key_digest

    epoch: dict[str, int] = {}
    cache: dict[str, tuple] = {}
    out: list[dict] = []
    for ev in events:
        if ev.is_write:
            epoch[ev.task_scope] = epoch.get(ev.task_scope, 0) + 1
            continue
        if not ev.is_read:
            continue
        e = epoch.get(ev.task_scope, 0)
        key = key_digest(("task", ev.task_scope, ev.tool, ev.input_key, e))
        provider = cache.get(key)
        if provider is not None:
            _, _, provider_fp = provider
            if provider_fp != ev.output_fp:
                out.append({"instance": ev.task_scope, "epoch": e,
                            "command": full_by_digest.get(ev.input_key, "<unrecovered>")})
            continue
        if ev.success:
            cache[key] = (ev.task_scope, ev.group_id, ev.output_fp)
    return out


def bash_share_of_e2e() -> float:
    """Fig. 3/Amdahl's mini-SWE bash-of-end-to-end-time number (20.9%), read live from
    the CSV it's already computed in (not recomputed here -- out of this script's scope)."""
    with M1_CSV.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["workload"] == "SWE-bench Lite":
                return float(row["tool_share_pct"])
    raise RuntimeError(f"SWE-bench Lite row not found in {M1_CSV}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    uv_events = load_swe_bench_lite()  # unmodified helper: is_read=True, is_write=False throughout
    instances = sorted({e.task_scope for e in uv_events})

    full_by_digest = load_full_commands()
    r_events, r_fallback = load_classified(full_by_digest, r_plus=False)
    rplus_events, rplus_fallback = load_classified(full_by_digest, r_plus=True)
    assert r_fallback == 0 and rplus_fallback == 0, (
        f"unverifiable-fulltext fallback fired ({r_fallback}/{rplus_fallback}) -- "
        "full-text recovery is expected to cover all 2285 events on this dataset"
    )

    # P: bash-wide profiling exclusion. Self-contained justification -- bash's own
    # same_task replay already has mismatch_hits > 0, which is exactly the SafeTools
    # allowlist test ("repeated keys never produced two fingerprints") failing for this
    # tool. Cross-checked against the independently-computed row1_determinism evidence.
    p_same = replay(uv_events, "same_task")
    p_global = replay(uv_events, "global")
    assert p_same.mismatch_hits > 0 and p_global.mismatch_hits > 0, "expected bash to fail the profiling test"
    if R1_EVIDENCE.exists():
        r1 = json.loads(R1_EVIDENCE.read_text(encoding="utf-8"))
        bash_cell = next(c for c in r1["nondeterministic_cells_with_hits(class3-7)"] if c[0] == "bash")
        assert (bash_cell[2], bash_cell[3]) == (p_global.mismatch_hits, p_global.hits), (
            f"row1_determinism cross-check drifted: {bash_cell} vs computed "
            f"{(p_global.mismatch_hits, p_global.hits)}"
        )
        print(f"P cross-check OK vs row1_determinism_summary.json: bash "
              f"{bash_cell[2]}/{bash_cell[3]} mismatch/hits (global) -> excluded from SafeTools allowlist")
    p_note_pool = (f"bash excluded from SafeTools-by-profiling allowlist: repeated (tool,key) pairs are not "
                   f"fingerprint-unique (same_task mismatch={p_same.mismatch_hits}/{p_same.hits}, "
                   f"global mismatch={p_global.mismatch_hits}/{p_global.hits}) -> a profiling pass would never "
                   f"admit this tool -> 0% served by construction (paper's design rule, see also "
                   f"x2_row1_determinism.py safetools_by_profiling)")

    rows: list[dict] = []
    for inst in instances:
        repo = repo_of(inst)
        uv_sub = [e for e in uv_events if e.task_scope == inst]
        r_sub = [e for e in r_events if e.task_scope == inst]
        rplus_sub = [e for e in rplus_events if e.task_scope == inst]

        s_u = replay(uv_sub, "same_task")
        rows.append(stats_row("U", "instance", inst, repo, s_u,
                               "reproduction of the paper's Fig. 11 number (is_write=False throughout, "
                               "as load_swe_bench_lite() has it) -- numerically identical to V here"))
        rows.append(stats_row("V", "instance", inst, repo, s_u,
                               "oracle: fingerprint-verified hits only, not deployable -- same formula as U"))
        rows.append(zero_row("P", "instance", inst, repo, s_u.calls, s_u.total_ms, s_u.total_bytes,
                              p_note_pool))
        s_r = replay(r_sub, "same_task")
        rows.append(stats_row("R", "instance", inst, repo, s_r,
                               "command-level read-only rule + per-instance write epoch (deployable)"))
        s_rp = replay(rplus_sub, "same_task")
        rows.append(stats_row("R_plus", "instance", inst, repo, s_rp,
                               "R, but python/python3/pytest runs are non-cacheable and do not bump the epoch"))

    s_u_pool = replay(uv_events, "same_task")
    s_u_pool_g = replay(uv_events, "global")
    rows.append(stats_row("U", "pooled", "ALL", "ALL", s_u_pool,
                           f"reproduction of the paper's 25.8%: {s_u_pool.avoided_ms:.1f}/{s_u_pool.total_ms:.1f} ms "
                           f"= {100*s_u_pool.avoided_ms/s_u_pool.total_ms:.2f}%; global policy adds "
                           f"{s_u_pool_g.hits - s_u_pool.hits} raw hits (all cross-repo) but "
                           f"{s_u_pool_g.mismatch_hits - s_u_pool.mismatch_hits} of them mismatch -- "
                           f"avoided_ms/avoided_bytes unchanged"))
    rows.append(stats_row("V", "pooled", "ALL", "ALL", s_u_pool,
                           "oracle ceiling, pooled -- same formula/number as U (see note on U)"))
    rows.append(zero_row("P", "pooled", "ALL", "ALL", s_u_pool.calls, s_u_pool.total_ms, s_u_pool.total_bytes,
                          p_note_pool))
    s_r_pool = replay(r_events, "same_task")
    rows.append(stats_row("R", "pooled", "ALL", "ALL", s_r_pool,
                           "command-level read-only rule + per-instance write epoch (deployable)"))
    s_rp_pool = replay(rplus_events, "same_task")
    rows.append(stats_row("R_plus", "pooled", "ALL", "ALL", s_rp_pool,
                           "R, but python/python3/pytest runs are non-cacheable and do not bump the epoch"))

    fieldnames = list(rows[0].keys())
    with (OUT / "swe_safe_reuse.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # -------------------- command_classes.csv --------------------
    by_text: dict[str, dict] = {}
    order = []
    for path in SWE_LITE_TRACE_PATHS:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("kind") != "tool" or row.get("is_finish_or_reset"):
                continue
            digest = str(row["input_digest"])
            full_text = full_by_digest.get(digest)
            text = normalize(full_text) if full_text is not None else normalize(str(row.get("input_preview") or ""))
            rec = by_text.get(text)
            if rec is None:
                is_ro, reason = classify_command(text) if full_text is not None else (False, "unverifiable-fulltext")
                rec = {"normalized_command": text, "class": reason, "is_mutating": not is_ro,
                       "n_calls": 0, "instances": set(), "total_elapsed_ms": 0.0,
                       "example_instance": row["agent_key"], "fulltext_recovered": full_text is not None}
                by_text[text] = rec
                order.append(text)
            rec["n_calls"] += 1
            rec["instances"].add(row["agent_key"])
            rec["total_elapsed_ms"] += float(row.get("elapsed_s") or 0.0) * 1000.0

    class_rows = []
    for text in order:
        rec = by_text[text]
        class_rows.append({
            "normalized_command": rec["normalized_command"], "class": rec["class"],
            "is_mutating": rec["is_mutating"], "n_calls": rec["n_calls"],
            "n_instances": len(rec["instances"]), "total_elapsed_ms": round(rec["total_elapsed_ms"], 1),
            "fulltext_recovered": rec["fulltext_recovered"], "example_instance": rec["example_instance"],
        })
    class_rows.sort(key=lambda r: (-r["n_calls"], r["normalized_command"]))
    with (OUT / "command_classes.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(class_rows[0].keys()))
        w.writeheader()
        w.writerows(class_rows)

    # -------------------- console summary --------------------
    print(f"\ndistinct normalized commands: {len(class_rows)} (of {sum(r['n_calls'] for r in class_rows)} calls)")
    class_counts = Counter(r["class"] for r in class_rows)
    print("class distribution (by distinct command form):", dict(class_counts.most_common()))

    print("\n=== pooled (n=15 instances, 2285 calls) ===")
    for policy, s in (("U", s_u_pool), ("V", s_u_pool), ("R", s_r_pool), ("R_plus", s_rp_pool)):
        print(f"{policy:8s} reads={s.read_calls:4d} hits={s.hits:4d} verified={s.verified_hits:4d} "
              f"mismatch(unsafe)={s.mismatch_hits:4d} time_saved={100*s.avoided_ms/s.total_ms:5.2f}% "
              f"bytes_saved={100*s.avoided_bytes/s.total_bytes:5.2f}%")
    print(f"{'P':8s} reads={s_u_pool.calls:4d} hits=0 verified=0 mismatch(unsafe)=0 time_saved=0.00% "
          f"bytes_saved=0.00%  (bash excluded, {p_global.mismatch_hits}/{p_global.hits} global mismatch/hits)")

    for label, ev_list, s in (("R", r_events, s_r_pool), ("R_plus", rplus_events, s_rp_pool)):
        unsafe = find_unsafe_serves(ev_list, full_by_digest)
        assert len(unsafe) == s.mismatch_hits, f"{label}: unsafe-serve listing ({len(unsafe)}) != mismatch_hits ({s.mismatch_hits})"
        if unsafe:
            print(f"\n{label} residual unsafe serves ({len(unsafe)}):")
            for u in unsafe:
                print(f"  {u['instance']} epoch={u['epoch']}  {u['command'][:200]!r}")
        else:
            print(f"\n{label} residual unsafe serves: 0")

    e2e_bash_pct = bash_share_of_e2e()
    r_time_saved_pct = 100 * s_r_pool.avoided_ms / s_r_pool.total_ms if s_r_pool.total_ms else 0.0
    print(f"\nbash share of end-to-end time (Fig. 3/Amdahl, from {M1_CSV.name}): {e2e_bash_pct:.2f}%")
    print(f"policy R tool-layer time saved: {r_time_saved_pct:.2f}%")
    print(f"-> end-to-end contribution of R: {e2e_bash_pct:.2f}% * {r_time_saved_pct:.2f}% = "
          f"{e2e_bash_pct * r_time_saved_pct / 100:.2f} percentage points of end-to-end time")


if __name__ == "__main__":
    main()
