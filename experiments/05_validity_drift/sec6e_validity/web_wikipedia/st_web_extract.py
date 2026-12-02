#!/usr/bin/env python3
"""ST-web Part A.1: July tool calls (query, output the agent saw, timestamp) for LATS and
AB-MCTS HotpotQA, from the 2026-07-26 capture that produced llm_trace_replay/*/trace.jsonl.

Sources (all read-only, same capture run):
  lats_hotpotqa/trace.jsonl                 request bodies (prompts carry "Action d: Search[..]" /
                                            "Observation d: .." pairs); t_arrival = absolute time
  lats_hotpotqa/capture_results.events.jsonl  one 'tool'/'search' event per call: term (input_preview),
                                            output_digest of the env step dict, start offset
  abmcts_hotpotqa/tool_events.jsonl         one row per DocstoreExplorer.search call: ts, input key
                                            digest, output digest of {"result", "document"}, error
  abmcts_hotpotqa/capture_results.events.jsonl  same calls in the same order, with task_index
  abmcts_hotpotqa/trace.jsonl               the few prompts (4 messages) that carry an observation

Only user/assistant messages are parsed; system messages hold few-shot examples
("Search[entity]", "Search[Colorado orogeny]", ...) and are ignored.

LATS July output per call: the env returns {"obs","reward","done","info"} and the recorder digests
stable_serialize(dict) (BLAKE2b-128). For every call we try each observation text seen in the
prompts for that term, with the call's question and steps = 1..15, and keep the one whose digest
equals the recorded output_digest -> 'exact' (the complete July output, verified). Otherwise the
longest prompt text is kept as 'prefix' (value/reflection prompts can cut an observation, e.g.
node_trajectory_to_text stops at the first ')').

AB-MCTS: responses were not logged, so a query text is known only if its input key digest
(p_object_runtime.lookup scheme) matches a candidate term (all LATS terms + AB-MCTS prompt terms).
Its July output is known as a digest of the full cached object {"result", "document"}.

Outputs (WORK; recording in RAW/rev1/st_web/): july_calls.jsonl, july_calls.csv, july_unique.csv,
july_extract_summary.json
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from st_web_common import (WORK, TRACE_DIR, norm, sha, is_list_result, read_jsonl,  # noqa: E402
                           write_jsonl, write_csv, write_json, iso)

from oit.trace_utils import stable_serialize  # noqa: E402  (the recorder's own serializer)

LATS = TRACE_DIR / "lats_hotpotqa"
ABM = TRACE_DIR / "abmcts_hotpotqa"
ACTION_RE = re.compile(r"^Action(?:\s*\d+)?\s*[:：]?\s*(.*)$", re.IGNORECASE)
INLINE_RE = re.compile(
    r"Action (\d+): (.*?)\nObservation \1: (.*?)(?=\n(?:Thought|Action) \d+:|\nThis trajectory is|\Z)", re.S)


def b2(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).hexdigest()


def key_digest(term: str) -> str:
    """p_object_runtime.PObjectRuntime.lookup key digest for docstore_search (as recorded)."""
    return b2(stable_serialize({"task": "hotpotqa", "tool": "docstore_search",
                                "input": {"term": term, "char_limit": None, "one_sentence": False,
                                          "top_k_results": 1},
                                "state_epoch": "immutable"}))


def search_term(action_line: str):
    """LATS _to_env_action / AB-MCTS to_env_action + env.step: 'search[<param>]' -> param."""
    a = action_line.strip()
    if "[" not in a or not a.endswith("]"):
        return None
    if a.split("[", 1)[0].strip().lower() != "search":
        return None
    return a.split("[", 1)[1][:-1]


def last_action(text: str):
    act = None
    for raw in text.split("\n"):
        m = ACTION_RE.match(raw.strip())
        if m:
            act = m.group(1).strip()
    return act


def prompt_observations(trace_path):
    """(term, obs, kind, seq): kind 'chat' = full observation message, 'inline' = inside a
    single user message (value/reflection prompts; may be truncated)."""
    out = []
    for row in read_jsonl(trace_path):
        msgs = json.loads(row["body"])["messages"]
        for a, u in zip(msgs, msgs[1:]):
            if a["role"] != "assistant" or u["role"] != "user":
                continue
            act = last_action(a["content"])
            term = search_term(act) if act else None
            m = re.match(r"^Observation (\d+): (.*)$", u["content"], re.S)
            if term is not None and m:
                out.append((term, m.group(2), "chat", row["seq"]))
        for m_ in msgs:
            if m_["role"] != "user" or "\nObservation " not in m_["content"]:
                continue
            for mm in INLINE_RE.finditer(m_["content"]):
                term = search_term(mm.group(2).strip())
                if term is not None:
                    out.append((term, mm.group(3), "inline", row["seq"]))
    return out


def lats_calls(obs_by_term):
    trace = read_jsonl(LATS / "trace.jsonl")
    ev = read_jsonl(LATS / "capture_results.events.jsonl")
    llm = [r for r in ev if r["kind"] == "llm"]
    diffs = [a - b for a, b in zip(sorted(r["t_arrival"] for r in trace), sorted(r["start_offset_s"] for r in llm))]
    t_base = statistics.median(diffs)
    questions = {r["sample_index"]: json.loads(r["question_preview"]) for r in ev if r.get("subtype") == "sample_start"}
    for r in ev:
        if r.get("subtype") == "sample_start":
            assert r["question_chars"] == len(r["question_preview"]), "question preview truncated"
    tools = [r for r in ev if r["kind"] == "tool" and r.get("subtype") == "search"]
    calls = []
    for r in sorted(tools, key=lambda r: r["start_offset_s"]):
        assert r["input_chars"] == len(r["input_preview"]), "term preview truncated"
        term = json.loads(r["input_preview"])
        q = questions[r["sample_index"]]
        exact = None
        cands = sorted({o for o, k in obs_by_term.get(term, [])}, key=len, reverse=True)
        for c in cands:
            for steps in range(1, 16):
                d = b2(stable_serialize({"obs": c, "reward": 0, "done": False,
                                         "info": {"steps": steps, "answer": None, "question": q}}))
                if d == r["output_digest"]:
                    exact = (c, steps)
                    break
            if exact:
                break
        if exact:
            obs, status, steps = exact[0], "exact", exact[1]
        elif cands:
            chat = [o for o, k in obs_by_term[term] if k == "chat"]
            obs, status, steps = (max(chat, key=len) if chat else cands[0]), "prefix", None
        else:
            obs, status, steps = None, "none", None
        calls.append({
            "system": "lats", "session": r["sample_index"], "t_start": t_base + r["start_offset_s"],
            "t_end": t_base + r["end_offset_s"], "term": term, "term_known": True,
            "input_key_digest": key_digest(term), "july_output_digest": r["output_digest"],
            "output_kind": "env_step_dict", "error": "", "july_obs": obs, "july_obs_status": status,
            "steps": steps, "question": q})
    return calls, t_base


def abmcts_calls(candidate_terms, obs_by_term):
    te = read_jsonl(ABM / "tool_events.jsonl")
    ev = [r for r in read_jsonl(ABM / "capture_results.events.jsonl") if r["kind"] == "tool"]
    assert len(te) == len(ev) and all(abs(a["elapsed_s"] - b["elapsed_s"]) < 1e-9 for a, b in zip(te, ev))
    by_digest = {key_digest(t): t for t in candidate_terms}
    calls = []
    for r, e in zip(te, ev):
        term = by_digest.get(r["input_digest"])
        obs = None
        status = "digest_only" if not r["error"] else "error"
        if term is not None:
            chat = [o for o, k in obs_by_term.get(term, []) if k == "chat"]
            if chat and not r["error"]:
                obs, status = max(chat, key=len), "prompt_text+digest"
        calls.append({
            "system": "abmcts", "session": e["task_index"] + 1, "t_start": r["ts"] - r["elapsed_s"],
            "t_end": r["ts"], "term": term, "term_known": term is not None,
            "input_key_digest": r["input_digest"],
            "july_output_digest": r["output_digest"] if not r["error"] else "",
            "output_kind": "result+document", "error": r["error"], "july_obs": obs,
            "july_obs_status": status, "steps": None, "question": None})
    return calls


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    lats_obs = prompt_observations(LATS / "trace.jsonl")
    ab_obs = prompt_observations(ABM / "trace.jsonl")
    obs_by_term = defaultdict(list)
    for term, obs, kind, _seq in lats_obs + ab_obs:
        obs_by_term[term].append((obs, kind))
    lc, t_base = lats_calls(obs_by_term)
    cand = sorted({c["term"] for c in lc} | {t for t, *_ in ab_obs} | {t for t, *_ in lats_obs})
    ac = abmcts_calls(cand, obs_by_term)
    calls = lc + ac
    for i, c in enumerate(calls):
        c["call_id"] = f"{c['system']}:{i}"
        c["july_obs_norm_sha"] = sha(norm(c["july_obs"])) if c["july_obs"] is not None else ""
        c["july_is_list"] = is_list_result(c["july_obs"]) if c["july_obs"] is not None else None
        c["t_start_iso"] = iso(c["t_start"])
    write_jsonl(WORK / "july_calls.jsonl", calls)
    write_csv(WORK / "july_calls.csv", calls,
              ["call_id", "system", "session", "t_start", "t_start_iso", "term", "term_known", "input_key_digest",
               "july_output_digest", "output_kind", "error", "july_obs_status", "steps", "july_obs_norm_sha",
               "july_is_list"])

    # unique queries (per term, across systems)
    uniq = {}
    for c in calls:
        if not c["term_known"]:
            continue
        u = uniq.setdefault(c["term"], {"term": c["term"], "input_key_digest": c["input_key_digest"],
                                        "systems": set(), "n_lats": 0, "n_abmcts": 0, "n_abmcts_ok": 0,
                                        "first_t": c["t_start"], "last_t": c["t_start"],
                                        "obs_variants": set(), "abmcts_digests": set(), "status": set()})
        u["systems"].add(c["system"])
        u["n_" + c["system"]] += 1
        if c["system"] == "abmcts" and not c["error"]:
            u["n_abmcts_ok"] += 1
            u["abmcts_digests"].add(c["july_output_digest"])
        u["first_t"] = min(u["first_t"], c["t_start"])
        u["last_t"] = max(u["last_t"], c["t_start"])
        if c["july_obs"] is not None:
            u["obs_variants"].add(norm(c["july_obs"]))
        u["status"].add(c["july_obs_status"])
    rows = []
    for u in sorted(uniq.values(), key=lambda u: u["first_t"]):
        july_obs = max(u["obs_variants"], key=len) if u["obs_variants"] else None
        rows.append({
            "term": u["term"], "input_key_digest": u["input_key_digest"], "systems": "+".join(sorted(u["systems"])),
            "n_lats": u["n_lats"], "n_abmcts": u["n_abmcts"], "n_abmcts_ok": u["n_abmcts_ok"],
            "first_t": u["first_t"], "first_t_iso": iso(u["first_t"]), "last_t": u["last_t"],
            "july_obs_status": "exact" if "exact" in u["status"] else (
                "prefix" if ("prefix" in u["status"] or "prompt_text+digest" in u["status"]) else
                ("digest_only" if "digest_only" in u["status"] else "none")),
            "n_obs_variants": len(u["obs_variants"]), "n_abmcts_digests": len(u["abmcts_digests"]),
            "abmcts_digest": sorted(u["abmcts_digests"])[0] if len(u["abmcts_digests"]) == 1 else "|".join(sorted(u["abmcts_digests"])),
            "july_is_list": is_list_result(july_obs) if july_obs is not None else "",
            "july_obs_norm_sha": sha(july_obs) if july_obs is not None else "",
            "july_obs_len": len(july_obs) if july_obs is not None else ""})
    write_csv(WORK / "july_unique.csv", rows)
    write_jsonl(WORK / "july_unique_obs.jsonl",
                [{"term": u["term"], "july_obs_variants": sorted(u["obs_variants"])} for u in uniq.values()])

    ab_unknown = sorted({c["input_key_digest"] for c in ac if not c["term_known"]})
    summ = {
        "lats_t_base_unix": t_base,
        "lats_calls": len(lc), "lats_unique_terms": len({c["term"] for c in lc}),
        "lats_obs_status": dict(Counter(c["july_obs_status"] for c in lc)),
        "lats_calls_list_results": sum(bool(c["july_is_list"]) for c in lc),
        "lats_window_utc": [iso(min(c["t_start"] for c in lc)), iso(max(c["t_start"] for c in lc))],
        "abmcts_calls": len(ac), "abmcts_errors": sum(bool(c["error"]) for c in ac),
        "abmcts_error_kinds": dict(Counter(c["error"][:60] for c in ac if c["error"])),
        "abmcts_unique_keys": len({c["input_key_digest"] for c in ac}),
        "abmcts_unique_keys_ok": len({c["input_key_digest"] for c in ac if not c["error"]}),
        "abmcts_keys_with_term_recovered": len({c["input_key_digest"] for c in ac if c["term_known"]}),
        "abmcts_ok_keys_with_term_recovered": len({c["input_key_digest"] for c in ac if c["term_known"] and not c["error"]}),
        "abmcts_calls_with_term": sum(c["term_known"] for c in ac),
        "abmcts_unrecovered_keys": ab_unknown,
        "abmcts_window_utc": [iso(min(c["t_start"] for c in ac)), iso(max(c["t_start"] for c in ac))],
        "abmcts_keys_multi_output_digest": sum(1 for k, v in _group(ac).items() if len(v) > 1),
        "prompt_pairs": {"lats_chat": sum(k == "chat" for *_, k, _s in [(t, o, k, s) for t, o, k, s in lats_obs]),
                         "lats_inline": sum(k == "inline" for t, o, k, s in lats_obs),
                         "abmcts_chat": sum(k == "chat" for t, o, k, s in ab_obs)},
        "unique_terms_total": len(rows),
        "unique_terms_with_july_text": sum(1 for r in rows if r["july_obs_status"] in ("exact", "prefix")),
        "unique_terms_exact": sum(1 for r in rows if r["july_obs_status"] == "exact"),
        "unique_terms_within_july_text_variants_gt1": sum(1 for r in rows if r["n_obs_variants"] > 1),
    }
    write_json(WORK / "july_extract_summary.json", summ)
    print(json.dumps(summ, indent=1, ensure_ascii=False))


def _group(ac):
    g = defaultdict(set)
    for c in ac:
        if not c["error"]:
            g[c["input_key_digest"]].add(c["july_output_digest"])
    return g


if __name__ == "__main__":
    main()
