#!/usr/bin/env python3
"""Shared pieces of the ST-SWE replay (HPCA'27: state-epoch validity on real repos).

Question answered by run/st_swe_replay.py + st_swe_analyze.py: when TwinHash reuses a cached bash
output inside a real SWE-bench checkout, does the unified state epoch (oit/state_epoch.py) keep
the served output equal to what the command would print *now* -- with the agent's own edits, and
with out-of-band edits by an external writer?

This module holds everything both scripts need:

  * load_instances()        the 15 mini-swe-agent (Qwen3-14B) SWE-bench Lite trajectories,
                            commands in execution order, recorded outputs/returncodes/timings,
                            digest-verified against trace.events.jsonl (same convention as
                            swe_safe_reuse.load_full_commands()).
  * classify(text)          the existing deployable read-only/mutating classifier (policy R),
                            imported unmodified from swe_safe_reuse.py.
  * infer_reads(text)       file/dir read set of a read-only command  (-> "fs:<inst>/<abs path>")
  * infer_writes(text)      write set of a mutating command, from the command text only
  * HELPER_SRC              in-container change detector (stat walk + content hashes + git status),
                            the "file-watch" change-signal source for ST-full / ST-full-git
  * docker helpers          run/exec/rm exactly as minisweagent.environments.docker does

Scope naming follows oit/state_epoch.py: "fs:<instance>/<absolute path>", e.g.
"fs:django__django-10914/testbed/django/core/files/storage.py"; every hierarchy hangs under GLOBAL.
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))  # experiments/
from common.paths import PROCESSED, RAW, TEMP  # noqa: E402

from oit.state_epoch import GLOBAL  # noqa: E402
from swe_safe_reuse import (  # noqa: E402  (read-only import: the existing policy-R classifier)
    PIPE_SEP,
    STATEMENT_SEP,
    classify_command,
    mask_quotes,
    normalize,
    top_level_split,
)

RUN_DIRS = [
    RAW / "swe_track" / "swe_lite_smoke_20260715_235151",
    RAW / "swe_track" / "swe_lite_smoke_20260716_004806",
]
OUT_DIR = PROCESSED / "sec6e_validity" / "swe_files"
RUNS_DIR = RAW / "rev1" / "st_swe" / "runs"
WORK_DIR = TEMP / "st_swe_work"
REPO = "/testbed"
# Roots the in-container change detector watches (stat walk). Everything the corpus reads lives
# under /testbed; /tmp and /root are the other places agents commonly write scratch files.
WATCH_ROOTS = ("/testbed", "/tmp", "/root")
TIMEOUT_CAP_S = 180
TOOL_VERSION = "bash@mini-swe-agent-2.4.5"


def blake16(text: str) -> str:
    """Output/input digest convention of integration/swe/object_trace.py."""
    return hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).hexdigest()


# --------------------------------------------------------------------------------------------
# Trajectories
# --------------------------------------------------------------------------------------------
@dataclass
class Cmd:
    idx: int                 # position in the instance's executed-command sequence (0-based)
    text: str                # exact command string the agent sent
    rec_output: str          # raw output the agent saw (trajectory extra.raw_output)
    rec_rc: int | None
    rec_exc: str
    rec_elapsed_s: float     # trace.events.jsonl elapsed_s (host wall time around docker exec)
    rec_start_s: float       # trace start_offset_s (for TTL clocks on the recorded timeline)
    is_ro: bool = False
    cls: str = ""


@dataclass
class Instance:
    iid: str
    run_dir: Path
    image: str
    env: dict
    cwd: str
    timeout_s: int
    interpreter: list
    cmds: list = field(default_factory=list)


def _traj_path(iid: str) -> tuple[Path, Path]:
    # xarray's first-run trajectory was never written (timing.csv: NO_TRAJ_FILE); its only
    # trajectory is in the second run. Every other instance is in the first run.
    for rd in RUN_DIRS:
        p = rd / "trajectories" / f"{iid}.traj.json"
        if p.exists():
            return rd, p
    raise FileNotFoundError(iid)


def list_instance_ids() -> list[str]:
    ids = set()
    for rd in RUN_DIRS:
        for p in (rd / "trajectories").glob("*.traj.json"):
            ids.add(p.name[: -len(".traj.json")])
    return sorted(ids)


def load_instance(iid: str) -> Instance:
    rd, tp = _traj_path(iid)
    data = json.loads(tp.read_text(encoding="utf-8"))
    envcfg = data["info"]["config"]["environment"]
    trace = []
    for line in (rd / "trace.events.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("kind") == "tool" and e.get("agent_key") == "minisweagent_" + iid:
            trace.append(e)
    tool_msgs = {m.get("tool_call_id"): m for m in data["messages"] if m.get("role") == "tool"}
    calls = []
    for m in data["messages"]:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            if fn.get("name") != "bash":
                continue
            args = json.loads(fn.get("arguments") or "{}")
            calls.append((tc.get("id"), args.get("command", "")))
    if len(calls) != len(trace):
        raise RuntimeError(f"{iid}: {len(calls)} tool calls vs {len(trace)} trace events")
    inst = Instance(
        iid=iid, run_dir=rd, image=envcfg["image"], env=dict(envcfg.get("env") or {}),
        cwd=envcfg.get("cwd") or REPO, timeout_s=min(int(envcfg.get("timeout") or 60), TIMEOUT_CAP_S),
        interpreter=list(envcfg.get("interpreter") or ["bash", "-c"]),
    )
    for (cid, text), ev in zip(calls, trace):
        if blake16(text) != ev["input_digest"]:
            raise RuntimeError(f"{iid}: command/trace digest mismatch at event {ev.get('event_id')}")
        if ev.get("is_finish_or_reset"):
            # final "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt": excluded, same
            # as every existing SWE analysis (2285-call corpus); it is always the last call.
            continue
        tm = tool_msgs.get(cid)
        if tm is None:
            raise RuntimeError(f"{iid}: executed call without tool message")
        ex = tm.get("extra") or {}
        out = ex.get("raw_output", "")
        if blake16(out) != ev["output_digest"]:
            raise RuntimeError(f"{iid}: recorded output digest mismatch at event {ev.get('event_id')}")
        ro, cls = classify(text)
        inst.cmds.append(Cmd(
            idx=len(inst.cmds), text=text, rec_output=out, rec_rc=ex.get("returncode"),
            rec_exc=ex.get("exception_info") or "", rec_elapsed_s=float(ev["elapsed_s"]),
            rec_start_s=float(ev["start_offset_s"]), is_ro=ro, cls=cls,
        ))
    return inst


def load_instances() -> list[Instance]:
    return [load_instance(i) for i in list_instance_ids()]


def classify(text: str) -> tuple[bool, str]:
    """Policy R's classifier, applied exactly as swe_safe_reuse.load_classified() applies it."""
    return classify_command(normalize(text))


# --------------------------------------------------------------------------------------------
# Minimal quote-aware word splitter (one pipeline stage)
# --------------------------------------------------------------------------------------------
@dataclass
class Word:
    text: str
    glob: bool = False       # contains an UNQUOTED * ? [  (shell would expand it)
    dynamic: bool = False    # contains an unquoted/double-quoted $ or ` (expansion)
    redir: str = ""          # non-empty -> this token is a redirection operator (e.g. ">", "2>>")


_REDIR_OP = re.compile(r"<<<|<<-|<<|<>|<&|<\(|>>|>&|>\||>\(|<|>")


def split_words(stage: str) -> list[Word]:
    words: list[Word] = []
    cur: list[str] = []
    st = {"glob": False, "dyn": False, "in": False}

    def flush():
        if st["in"]:
            words.append(Word("".join(cur), st["glob"], st["dyn"]))
        cur.clear()
        st.update(glob=False, dyn=False)
        st["in"] = False

    i, n = 0, len(stage)
    while i < n:
        c = stage[i]
        if c in " \t\n":
            flush()
            i += 1
            continue
        if c == "\\":
            if i + 1 < n and stage[i + 1] != "\n":
                cur.append(stage[i + 1])
                st["in"] = True
            i += 2
            continue
        if c == "'":
            j = stage.find("'", i + 1)
            j = n if j < 0 else j
            cur.append(stage[i + 1:j])
            st["in"] = True
            i = j + 1
            continue
        if c == '"':
            j = i + 1
            while j < n and stage[j] != '"':
                if stage[j] == "\\" and j + 1 < n and stage[j + 1] in '"\\$`\n':
                    cur.append(stage[j + 1])
                    j += 2
                    continue
                if stage[j] in "$`":
                    st["dyn"] = True
                cur.append(stage[j])
                j += 1
            st["in"] = True
            i = j + 1
            continue
        if c in "$`":
            st["dyn"] = True
            cur.append(c)
            st["in"] = True
            i += 1
            continue
        if c == "&" and stage.startswith("&>", i):
            flush()
            op = "&>>" if stage.startswith("&>>", i) else "&>"
            words.append(Word(op, redir=op))
            i += len(op)
            continue
        if c in "<>":
            fd = ""
            if st["in"] and "".join(cur).isdigit() and not st["glob"] and not st["dyn"]:
                fd = "".join(cur)
                cur.clear()
                st["in"] = False
            else:
                flush()
            op = _REDIR_OP.match(stage, i).group(0)
            words.append(Word(fd + op, redir=fd + op, dynamic=op.endswith("(")))
            i += len(op)
            continue
        if c in "*?[":
            st["glob"] = True
        cur.append(c)
        st["in"] = True
        i += 1
    flush()
    return words


def _resolve(w: Word, cwd: str | None) -> tuple[str | None, bool]:
    """Word -> (absolute normalized path or None if unknowable, is_glob_prefix)."""
    if w.dynamic:
        return None, False
    p = w.text
    if p.startswith("~"):
        p = "/root" + p[1:]
    is_glob = False
    if w.glob:
        parts = p.split("/")
        keep = []
        for part in parts:
            if any(ch in part for ch in "*?["):
                break
            keep.append(part)
        p = "/".join(keep) or ("/" if p.startswith("/") else ".")
        is_glob = True
    if not p.startswith("/"):
        if cwd is None:
            return None, is_glob
        p = posixpath.join(cwd, p)
    p = posixpath.normpath(p)
    if p.startswith("//"):
        p = "/" + p.lstrip("/")
    return p, is_glob


# Per-command option tables (options that consume the NEXT word when not glued).
_ARG_SHORT = {
    "grep": set("efABCmdD"), "egrep": set("efABCmdD"), "fgrep": set("efABCmdD"),
    "rg": set("efABCmgtTjM"),
    "head": set("nc"), "tail": set("ncs"), "nl": set("bdfhilnsvw"),
    "sed": set("efl"), "awk": set("Ffv"), "ls": set("IwT"), "diff": set("UCxXIFL"),
    "cat": set(), "wc": set(),
}
_ARG_LONG = {
    "grep": {"--regexp", "--file", "--after-context", "--before-context", "--context", "--max-count",
             "--include", "--exclude", "--exclude-dir", "--exclude-from", "--label", "--devices",
             "--directories", "--binary-files"},
    "sed": {"--expression", "--file", "--line-length"},
    "diff": {"--label", "--exclude", "--exclude-from", "--ignore-matching-lines", "--unified", "--context"},
    "ls": {"--hide", "--ignore", "--width", "--tabsize", "--format", "--sort", "--time", "--quoting-style",
           "--indicator-style", "--block-size"},
    "rg": {"--regexp", "--file", "--glob", "--type", "--type-not", "--max-count", "--after-context",
           "--before-context", "--context", "--max-depth"},
}
_ARG_LONG["egrep"] = _ARG_LONG["fgrep"] = _ARG_LONG["grep"]


def _parse_opts(cmd: str, words: list[Word]) -> tuple[list[Word], set[str], list[Word]]:
    """GNU-style option parsing (options may follow operands). Returns (operands, flags, optargs)."""
    short_arg = _ARG_SHORT.get(cmd, set())
    long_arg = _ARG_LONG.get(cmd, set())
    operands, flags, optargs = [], set(), []
    i, n = 0, len(words)
    after_dd = False
    while i < n:
        w = words[i]
        t = w.text
        if after_dd or w.dynamic or not t.startswith("-") or t == "-" or len(t) < 2:
            operands.append(w)
            i += 1
            continue
        if t == "--":
            after_dd = True
            i += 1
            continue
        if t.startswith("--"):
            name = t.split("=", 1)[0]
            flags.add(name)
            if "=" not in t and name in long_arg and i + 1 < n:
                optargs.append((name, words[i + 1]))
                i += 2
                continue
            if "=" in t:
                optargs.append((name, Word(t.split("=", 1)[1])))
            i += 1
            continue
        # short cluster, e.g. -rn, -A5, -nA 5, -20
        body = t[1:]
        if body.isdigit():
            flags.add("-" + body)
            i += 1
            continue
        consumed_next = False
        for k, ch in enumerate(body):
            flags.add("-" + ch)
            if ch in short_arg:
                rest = body[k + 1:]
                if rest:
                    optargs.append(("-" + ch, Word(rest)))
                elif i + 1 < n:
                    optargs.append(("-" + ch, words[i + 1]))
                    consumed_next = True
                break
        i += 2 if consumed_next else 1
    return operands, flags, optargs


@dataclass
class ReadSet:
    paths: list = field(default_factory=list)   # absolute paths; each covers its own subtree
    unknown: bool = False                       # a read target could not be determined
    notes: list = field(default_factory=list)


def _stage_reads(words: list[Word], cwd: str, rs: ReadSet) -> None:
    if not words:
        return
    cmd = words[0].text.rsplit("/", 1)[-1]
    args = words[1:]
    if any(w.redir for w in words):
        rs.unknown = True
        rs.notes.append("redirection-in-read")
        return

    def add(ws: list[Word]):
        for w in ws:
            if w.text in ("-", "/dev/stdin"):
                continue
            p, _ = _resolve(w, cwd)
            if p is None:
                rs.unknown = True
                rs.notes.append(f"dynamic:{w.text[:40]}")
                continue
            if p == "/dev/null":
                continue
            rs.paths.append(p)

    if cmd in ("cat", "nl", "wc", "head", "tail", "tac"):
        ops, _, _ = _parse_opts(cmd, args)
        add(ops)  # no operands -> reads its stdin (the pipe), nothing on the filesystem
    elif cmd in ("grep", "egrep", "fgrep", "rg"):
        ops, flags, optargs = _parse_opts(cmd, args)
        has_e = any(name in ("-e", "-f", "--regexp", "--file") for name, _ in optargs)
        pats = ops if has_e else ops[1:]
        for name, w in optargs:
            if name in ("-f", "--file"):
                add([w])
        recursive = cmd == "rg" or bool(flags & {"-r", "-R", "--recursive", "--dereference-recursive"})
        if not pats and recursive:
            pats = [Word(".")]
        add(pats)
    elif cmd == "find":
        roots = []
        k = 0
        while k < len(args) and args[k].text in ("-H", "-L", "-P"):
            k += 1
        while k < len(args):
            t = args[k].text
            if t.startswith("-") or t in ("(", "!", ")", ","):
                break
            roots.append(args[k])
            k += 1
        add(roots or [Word(".")])
    elif cmd == "ls":
        ops, _, _ = _parse_opts(cmd, args)
        add(ops or [Word(".")])
    elif cmd == "diff":
        ops, _, _ = _parse_opts(cmd, args)
        add(ops)
    elif cmd == "sed":
        ops, _, optargs = _parse_opts(cmd, args)
        has_e = any(name in ("-e", "-f", "--expression", "--file") for name, _ in optargs)
        for name, w in optargs:
            if name in ("-f", "--file"):
                add([w])
        add(ops if has_e else ops[1:])
    elif cmd == "awk":
        ops, _, optargs = _parse_opts(cmd, args)
        has_f = any(name == "-f" for name, _ in optargs)
        for name, w in optargs:
            if name == "-f":
                add([w])
        files = ops if has_f else ops[1:]
        add([w for w in files if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w.text)])
    elif cmd == "git":
        # git status/diff/log/show/grep read worktree + index + refs: the repository scope.
        rs.paths.append(REPO)
    else:
        rs.unknown = True
        rs.notes.append(f"unparsed-read-cmd:{cmd}")


def infer_reads(text: str, cwd: str = REPO) -> ReadSet:
    """Read set of a command the classifier calls read-only (no redirection/heredoc/cd by
    construction). Each returned path covers its subtree (file -> itself, dir -> descendants)."""
    rs = ReadSet()
    for stmt in top_level_split(text, STATEMENT_SEP):
        for stage in top_level_split(stmt, PIPE_SEP):
            if stage.strip():
                _stage_reads(split_words(stage), cwd, rs)
    rs.paths = sorted(set(rs.paths))
    return rs


# --------------------------------------------------------------------------------------------
# Write-set inference from command text (ST-internal-fine)
# --------------------------------------------------------------------------------------------
_HEREDOC = re.compile(r"<<(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")


def strip_heredoc_bodies(text: str) -> str:
    """Drop heredoc bodies (they are stdin data, not shell syntax) so the remaining text can be
    split into statements; the operator line itself (with its redirections) is kept."""
    out_lines, lines = [], text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        out_lines.append(line)
        masked = mask_quotes(line)
        delims = [m.group(3) for m in _HEREDOC.finditer(masked)] if "<<" in masked else []
        # mask_quotes blanks a quoted delimiter ('EOF'); recover it from the raw line instead
        if "<<" in masked and not delims:
            delims = [m.group(3) for m in _HEREDOC.finditer(line)]
        i += 1
        for d in delims:
            while i < len(lines) and lines[i].strip() != d:
                i += 1
            i += 1  # skip the delimiter line
    return "\n".join(out_lines)


_READONLY_CMDS = {"cat", "head", "tail", "nl", "wc", "ls", "diff", "grep", "egrep", "fgrep", "rg",
                  "echo", "printf", "true", "false", "pwd", "which", "type", "test", "[", "sleep",
                  "sort", "uniq", "cut", "tr", "basename", "dirname", "date", "env", "whoami"}
_GIT_READONLY = {"status", "diff", "log", "show", "grep", "blame", "ls-files", "rev-parse", "describe",
                 "shortlog", "cat-file", "ls-tree"}
_UNKNOWN_WRITERS = {"python", "python3", "pytest", "py.test", "pip", "pip3", "conda", "make", "bash", "sh",
                    "source", ".", "sudo", "nano", "vi", "vim", "emacs", "perl", "ruby", "node", "npm",
                    "patch", "tox", "nox", "setup.py", "eval", "exec"}


@dataclass
class WriteSet:
    paths: list = field(default_factory=list)
    unknown: bool = False
    notes: list = field(default_factory=list)


def infer_writes(text: str, cwd0: str = REPO) -> WriteSet:
    """Write set of a command, from its text alone (what TwinHash sees at call time)."""
    ws = WriteSet()
    body = strip_heredoc_bodies(text)
    masked = mask_quotes(body)
    # subshells / brace groups / process substitution make cwd tracking unreliable
    if re.search(r"(^|[^$])\(", masked) or re.search(r"(^|\s)\{(\s|$)", masked):
        if re.search(r"(^|[;&|\s(])cd(\s|$)", masked):
            ws.unknown = True
            ws.notes.append("subshell+cd")
    cwd: str | None = cwd0

    def add(w: Word, why: str):
        p, _ = _resolve(w, cwd)
        if p is None:
            ws.unknown = True
            ws.notes.append(f"{why}:unresolvable:{w.text[:40]}")
        elif p != "/dev/null" and not p.startswith("/dev/"):
            ws.paths.append(p)

    for stmt in top_level_split(body, STATEMENT_SEP):
        for stage in top_level_split(stmt, PIPE_SEP):
            if not stage.strip():
                continue
            words = split_words(stage)
            plain: list[Word] = []
            k = 0
            while k < len(words):
                w = words[k]
                if w.redir:
                    op = w.redir.lstrip("0123456789")
                    if op in (">", ">>", ">|", "&>", "&>>", "<>"):
                        if k + 1 < len(words):
                            add(words[k + 1], "redirect")
                        k += 2
                        continue
                    if op.endswith("("):  # process substitution: arbitrary command
                        ws.unknown = True
                        ws.notes.append("process-substitution")
                    k += 2 if op in ("<", "<<", "<<-", "<<<", ">&", "<&") else 1
                    continue
                plain.append(w)
                k += 1
            # skip leading VAR=value assignments and subshell/brace punctuation
            while plain and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", plain[0].text) or plain[0].text in ("(", "{")):
                plain = plain[1:]
            if not plain:
                continue
            cmd = plain[0].text.lstrip("({").rsplit("/", 1)[-1]
            args = plain[1:]
            if plain[0].dynamic:
                ws.unknown = True
                ws.notes.append("dynamic-command")
                continue
            if cmd == "cd":
                if not args:
                    cwd = "/root"
                else:
                    p, _ = _resolve(args[0], cwd)
                    cwd = p  # None -> later relative paths are unknowable
                continue
            if cmd in ("export", "unset", "set", "alias", ":"):
                continue
            if cmd == "sed":
                ops, flags, optargs = _parse_opts("sed", args)
                inplace = [f for f in flags if f == "-i" or f.startswith("--in-place")]
                # glued suffix: -i.bak  (the parser records "-i" then stops at the first char;
                # recover the suffix from the raw token)
                suffixes = []
                for w in args:
                    m = re.match(r"^-[a-zA-Z]*i(\S+)$", w.text) if w.text.startswith("-") and not w.text.startswith("--") else None
                    if m and "i" in w.text[1:]:
                        suffixes.append(m.group(1))
                    if w.text.startswith("--in-place="):
                        suffixes.append(w.text.split("=", 1)[1])
                if inplace:
                    has_e = any(name in ("-e", "-f", "--expression", "--file") for name, _ in optargs)
                    files = ops if has_e else ops[1:]
                    for w in files:
                        add(w, "sed-i")
                        for sfx in suffixes:
                            add(Word(w.text + sfx, w.glob, w.dynamic), "sed-i-backup")
                continue
            if cmd in ("rm", "rmdir", "mkdir", "touch", "truncate", "shred", "unlink"):
                ops, _, _ = _parse_opts(cmd, args)
                for w in ops:
                    add(w, cmd)
                continue
            if cmd in ("chmod", "chown", "chgrp"):
                ops, _, _ = _parse_opts(cmd, args)
                for w in ops[1:]:
                    add(w, cmd)
                continue
            if cmd in ("mv", "cp", "ln", "install", "rsync"):
                ops, flags, _ = _parse_opts(cmd, args)
                targets = ops if cmd == "mv" else ops[-1:]
                for w in targets:
                    add(w, cmd)
                continue
            if cmd == "tee":
                ops, _, _ = _parse_opts(cmd, args)
                for w in ops:
                    add(w, "tee")
                continue
            if cmd == "dd":
                for w in args:
                    if w.text.startswith("of="):
                        add(Word(w.text[3:], w.glob, w.dynamic), "dd")
                continue
            if cmd == "find":
                roots, k = [], 0
                while k < len(args) and args[k].text in ("-H", "-L", "-P"):
                    k += 1
                while k < len(args) and not (args[k].text.startswith("-") or args[k].text in ("(", "!", ")", ",")):
                    roots.append(args[k])
                    k += 1
                roots = roots or [Word(".")]
                texts = [a.text for a in args]
                risky = False
                if "-delete" in texts or any(t.startswith("-fprint") or t == "-fls" for t in texts):
                    risky = True
                for j, t in enumerate(texts):
                    if t in ("-exec", "-execdir", "-ok", "-okdir") and j + 1 < len(texts):
                        sub = texts[j + 1].rsplit("/", 1)[-1]
                        if sub == "sed":
                            sub_words = args[j + 2:]
                            if any(x.text.startswith("-i") or x.text.startswith("--in-place") for x in sub_words):
                                risky = True
                        elif sub not in _READONLY_CMDS:
                            risky = True
                if risky:
                    for w in roots:
                        add(w, "find-exec/delete")
                continue
            if cmd == "xargs":
                sub = None
                for w in args:
                    if not w.text.startswith("-"):
                        sub = w.text.rsplit("/", 1)[-1]
                        break
                if sub not in _READONLY_CMDS and sub != "sed":
                    ws.unknown = True
                    ws.notes.append(f"xargs:{sub}")
                elif sub == "sed" and any(x.text.startswith("-i") for x in args):
                    ws.unknown = True
                    ws.notes.append("xargs-sed-i")
                continue
            if cmd == "git":
                sub = next((a.text for a in args if not a.text.startswith("-")), "")
                if sub not in _GIT_READONLY:
                    ws.paths.append(REPO)   # git write of unknown extent: the whole repository
                    ws.notes.append(f"git-{sub}")
                continue
            if cmd == "awk":
                if ">" in stage:
                    ws.unknown = True
                    ws.notes.append("awk-redirect")
                continue
            if cmd in _READONLY_CMDS:
                continue
            ws.unknown = True
            ws.notes.append(f"unknown-writer:{cmd}")
    ws.paths = sorted(set(ws.paths))
    return ws


def scope(inst: str, abspath: str) -> str:
    """'fs:<instance>/<absolute path>' (oit/state_epoch.py naming)."""
    return "fs:" + inst + abspath if abspath.startswith("/") else "fs:" + inst + "/" + abspath


def repo_scope(inst: str) -> str:
    return scope(inst, REPO)


def under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def watched(path: str) -> bool:
    return any(under(path, r) for r in WATCH_ROOTS)


# --------------------------------------------------------------------------------------------
# In-container change detector ("file-watch" signal source).
#
# Runs as ONE long-lived process per container:  docker exec -i <c> /opt/miniconda3/bin/python3 -u -c SRC
# (the image's base interpreter, not the agent's conda env, so it cannot be broken by the agent).
# JSON line protocol on stdin/stdout. It never writes into the container except for the explicit
# "inject" op (the external writer). It keeps the previous snapshot in memory and returns diffs:
#   walk : lstat of every entry under WATCH_ROOTS (minus /testbed/.git); a file whose stat tuple
#          changed is re-hashed (BLAKE2b-128) to tell content changes from metadata-only changes.
#   git  : `git status --porcelain=v2 -z -uall --no-renames` (+ HEAD oid) and content hashes of
#          every listed path -- the "git status + hashes of tracked/untracked files" signal.
# --------------------------------------------------------------------------------------------
HELPER_SRC = r'''
import os, sys, json, time, hashlib, subprocess, stat as S
ROOTS = %(roots)r
EXCL = %(excl)r
REPO = %(repo)r
BIG = 64 << 20
state, hashes = {}, {}
gstate, ghead, glogical = {}, None, None

def fhash(p, size=None):
    if size is not None and size > BIG:
        return "big:%%d" %% size
    h = hashlib.blake2b(digest_size=16)
    try:
        with open(p, "rb") as f:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()
    except OSError as e:
        return "err:" + e.__class__.__name__

def lsig(p, st):
    m = st.st_mode
    if S.S_ISDIR(m): k = "d"
    elif S.S_ISREG(m): k = "f"
    elif S.S_ISLNK(m): k = "l"
    else: k = "o"
    return (k, st.st_size, st.st_mtime_ns, st.st_ctime_ns, m, st.st_ino)

def walk():
    out = {}
    stack = []
    for r in ROOTS:
        try:
            st = os.lstat(r)
        except OSError:
            continue
        out[r] = lsig(r, st)
        if out[r][0] == "d":
            stack.append(r)
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                p = e.path
                if p in EXCL:
                    continue
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                sig = lsig(p, st)
                out[p] = sig
                if sig[0] == "d":
                    stack.append(p)
    return out

def content(p, sig):
    if sig[0] == "f":
        return fhash(p, sig[1])
    if sig[0] == "l":
        try:
            return "link:" + os.readlink(p)
        except OSError:
            return "link:?"
    return None

def git_status():
    r = subprocess.run(["git", "-C", REPO, "status", "--porcelain=v2", "-z", "-uall", "--no-renames", "--branch"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    head, ent, logical = None, {}, []
    for rec in r.stdout.decode("utf-8", "replace").split("\0"):
        if not rec:
            continue
        if rec.startswith("# branch.oid "):
            head = rec[len("# branch.oid "):]
        elif rec.startswith("1 "):
            f = rec.split(" ", 8)
            ent[f[8]] = f[1] + " " + f[4] + " " + f[7]
            if f[1][0] != ".":  # staged (index != HEAD); worktree-only edits leave the index alone
                logical.append((f[8], f[1][0], f[4], f[7]))
        elif rec.startswith("u "):
            f = rec.split(" ", 10)
            ent[f[10]] = "u " + f[1]
            logical.append((f[10], "u", "", ""))
        elif rec.startswith("? "):
            ent[rec[2:]] = "?"
    return r.returncode, head, ent, tuple(sorted(logical))

def do_git():
    global gstate, ghead, glogical
    t0 = time.perf_counter()
    rc, head, ent, logical = git_status()
    t1 = time.perf_counter()
    new = {}
    nb = 0
    for rel, e in ent.items():
        p = os.path.join(REPO, rel)
        try:
            st = os.lstat(p)
            c = content(p, lsig(p, st))
            nb += st.st_size if S.S_ISREG(st.st_mode) else 0
        except OSError:
            c = "absent"
        new[rel] = (e, c)
    t2 = time.perf_counter()
    changed = sorted(r for r in set(new) | set(gstate) if new.get(r) != gstate.get(r))
    res = {"t_git": t1 - t0, "t_ghash": t2 - t1, "n_git": len(new), "b_ghash": nb, "git_rc": rc,
           "git": [os.path.join(REPO, r) for r in changed],
           "head_changed": ghead is not None and head != ghead,
           "index_changed": glogical is not None and logical != glogical}
    gstate, ghead, glogical = new, head, logical
    return res

def do_walk(initial=False):
    global state, hashes
    t0 = time.perf_counter()
    new = walk()
    t1 = time.perf_counter()
    changes = []
    nh = nb = 0
    if initial:
        for p, sig in new.items():
            c = content(p, sig)
            if c is not None:
                hashes[p] = c
                if sig[0] == "f":
                    nh += 1
                    nb += sig[1]
    else:
        for p, sig in new.items():
            old = state.get(p)
            if old == sig:
                continue
            if old is None:
                c = content(p, sig)
                if c is not None:
                    hashes[p] = c
                if sig[0] == "f":
                    nh += 1
                    nb += sig[1]
                changes.append([p, "add", sig[0], 1])
                continue
            if sig[0] != old[0]:
                c = content(p, sig)
                hashes[p] = c
                changes.append([p, "mod", sig[0], 1])
                continue
            fields = "".join(ch for ch, a, b in zip("smcpi", old[1:], sig[1:]) if a != b)
            if sig[0] in ("f", "l"):
                c = content(p, sig)
                if sig[0] == "f":
                    nh += 1
                    nb += sig[1]
                cc = 1 if c != hashes.get(p) else 0
                hashes[p] = c
                changes.append([p, "mod", sig[0], cc, fields])
            else:
                changes.append([p, "mod", sig[0], 0, fields])
        for p in state:
            if p not in new:
                hashes.pop(p, None)
                changes.append([p, "del", state[p][0], 1])
    t2 = time.perf_counter()
    state = new
    return {"t_walk": t1 - t0, "t_whash": t2 - t1, "n_walk": len(new), "n_whash": nh, "b_whash": nb,
            "walk": changes}

def handle(req):
    op = req.get("op")
    if op in ("init", "snap"):
        # git first: its own index refresh (and the overlayfs copy-up it may trigger) then lands
        # in THIS snapshot's walk state instead of being attributed to the next command
        t0 = time.perf_counter()
        res = do_git()
        res.update(do_walk(initial=(op == "init")))
        res["t_total"] = time.perf_counter() - t0
        return res
    if op == "exists":
        return {"files": [p for p in req["paths"] if os.path.isfile(p)]}
    if op == "inject":
        p = req["path"]
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            last = b""
            if size:
                f.seek(size - 1)
                last = f.read(1)
        with open(p, "ab") as f:
            if size and last != b"\n":
                f.write(b"\n")
            f.write(req["line"].encode("utf-8") + b"\n")
        return {"size_before": size, "size_after": os.path.getsize(p)}
    if op == "dup":
        # adversarial external edit: insert, right after a line that a later read displays, a
        # commented copy of that line (valid Python; visible to grep/cat/sed of the file)
        p = req["path"]
        with open(p, "rb") as f:
            data = f.read()
        lines = data.decode("utf-8", "surrogateescape").split("\n")
        hay = req["haystack"]
        cands = [k for k, L in enumerate(lines)
                 if len(L.strip()) >= 4 and not L.rstrip().endswith("\\") and L.strip() in hay]
        if not cands:
            return {"mode": "none", "n_cands": 0}
        k = cands[min(len(cands) - 1, int(req["u"] * len(cands)))]
        L = lines[k]
        indent = L[: len(L) - len(L.lstrip())]
        lines.insert(k + 1, indent + "# " + req["marker"] + ": " + L.strip())
        out = "\n".join(lines).encode("utf-8", "surrogateescape")
        with open(p, "wb") as f:
            f.write(out)
        return {"mode": "dup", "line_no": k + 2, "n_cands": len(cands), "size_before": len(data),
                "size_after": len(out)}
    if op == "quit":
        return {"bye": 1}
    return {"error": "bad op"}

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        out = handle(req)
        out["ok"] = 1
    except Exception as e:
        out = {"ok": 0, "error": repr(e)}
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
    if line and '"quit"' in line:
        break
''' % {"roots": list(WATCH_ROOTS), "excl": [REPO + "/.git"], "repo": REPO}


class Helper:
    """Host side of the in-container change detector."""

    def __init__(self, container: str, python: str = "/opt/miniconda3/bin/python3"):
        self.proc = subprocess.Popen(
            ["docker", "exec", "-i", container, python, "-u", "-c", HELPER_SRC],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            self.q.put(line)
        self.q.put(None)

    def request(self, req: dict, timeout: float = 300.0) -> dict:
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.q.get(timeout=timeout)
        if line is None:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"helper died: {err[-2000:]}")
        res = json.loads(line)
        if not res.get("ok"):
            raise RuntimeError(f"helper error: {res.get('error')}")
        res["t_roundtrip"] = time.perf_counter() - t0
        return res

    def close(self):
        try:
            if self.proc.poll() is None:
                self.request({"op": "quit"}, timeout=10)
        except Exception:
            pass
        try:
            self.proc.kill()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------
# Docker, exactly as minisweagent.environments.docker.DockerEnvironment (v2.4.5) does it
# --------------------------------------------------------------------------------------------
def docker_run(image: str, name: str, cwd: str) -> str:
    # agent: docker run -d --name <n> -w <cwd> --rm <image> sleep 2h   (+ --pull never: no pulls)
    r = subprocess.run(
        ["docker", "run", "-d", "--pull", "never", "--label", "st_swe=1", "--name", name, "-w", cwd,
         "--rm", image, "sleep", "2h"],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        raise RuntimeError(f"docker run failed: {r.stderr.strip()[:500]}")
    return r.stdout.strip()


def docker_rm(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True, timeout=120)


def docker_exec(container: str, command: str, inst: Instance) -> dict:
    """One agent tool call: same argv, env, cwd, stderr->stdout merge, decoding and timeout
    handling as DockerEnvironment.execute()."""
    cmd = ["docker", "exec", "-w", inst.cwd]
    for k, v in inst.env.items():
        cmd.extend(["-e", f"{k}={v}"])
    cmd.extend([container, *inst.interpreter, command])
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, text=True, timeout=inst.timeout_s, encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = {"output": r.stdout, "returncode": r.returncode, "exception_info": ""}
    except Exception as e:  # noqa: BLE001 -- mirrors the agent's catch-all
        raw = getattr(e, "output", None)
        raw = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
        out = {"output": raw, "returncode": -1,
               "exception_info": f"An error occurred while executing the command: {e}"}
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def list_st_containers() -> list[str]:
    r = subprocess.run(["docker", "ps", "-a", "--filter", "label=st_swe=1", "--format", "{{.Names}}"],
                       capture_output=True, text=True, timeout=60)
    return [x for x in r.stdout.split() if x]


if __name__ == "__main__":
    # static self-check over the whole corpus: loading, digest alignment, scope inference
    insts = load_instances()
    n = sum(len(i.cmds) for i in insts)
    print(f"{len(insts)} instances, {n} executed non-final commands")
