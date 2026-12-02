#!/usr/bin/env python3
"""ST-web Part A: real change on live Wikipedia, July capture (2026-07-26) vs now, and clock
policies on the recorded query stream.

Inputs (all produced by the other st_web_* scripts):
  july_calls.jsonl        st_web_extract.py
  requery_pass1.jsonl     st_web_requery.py (now); requery_pass2.jsonl (optional, minutes later)
  revisions.json          st_web_revisions.py
  diagnose.json           st_web_diagnose.py (optional: July page of changed-not-edited queries)

Comparison of one query (term), July vs now:
  visible   LATS: the recorder's July output digest is over the env step dict {"obs", "reward",
            "done", "info"}; we rebuild it with the NOW observation (same question, steps 1..15) ->
            equal digest = the agent saw byte-identical text (exact; no prefix matching needed).
            AB-MCTS-only terms: prompt text vs now text (normalized).
  object    AB-MCTS: digest of the cached object {"result", "document"} (first paragraph + first 4000
            chars of the article + summary) recomputed now with the same serializer.
  changed   = visible comparison when available, else object comparison.
Edited: the page the query resolved to has a revision with timestamp in (first July call, now].
The July page is the page it resolves to now, unless st_web_diagnose.py identified another page
whose current lead section equals the July text (resolution change).

Policies (st_web_policies.py, all through oit/state_epoch.py) are replayed on each system's stream:
July reads in real order and time, then one read per query at its real re-query time ('now').
The truth of a July read is the output recorded for that call; of the now read, the re-query.
ST-rev+audit uses random audit draws -> mean over 200 seeds.

Outputs: partA_terms.csv, partA_attribution.csv, partA_policies.csv, partA_0725_audit.csv,
         partA_summary.json
"""
from __future__ import annotations

import bisect
import difflib
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_web_common import (OUT, RAW_ROOT, stage, NO_RESULT, norm, sha, is_list_result, read_jsonl,  # noqa: E402
                           write_csv, write_json, parse_iso, iso)
from st_web_policies import Read, build_policies, HOUR, DAY, WEEK  # noqa: E402

from oit.trace_utils import stable_serialize  # noqa: E402

TTLS = [(HOUR, "1h"), (DAY, "1d"), (WEEK, "1w"), (30 * DAY, "30d")]
AUDIT_SEEDS = 200


def b2(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).hexdigest()


def lats_digest(obs: str, question: str, steps: int) -> str:
    return b2(stable_serialize({"obs": obs, "reward": 0, "done": False,
                                "info": {"steps": steps, "answer": None, "question": question}}))


LIST_OBJECT_DIGEST = b2(stable_serialize({"result": NO_RESULT, "document": None}))


class Revs:
    """rev_at(title, t) from revisions.json (window revisions + anchor)."""

    def __init__(self, path: Path):
        js = json.loads(path.read_text(encoding="utf-8"))
        self.window_start = parse_iso(js["window_start"])
        self.window_end = parse_iso(js["window_end"])
        self.pages = {}
        for title, p in js["pages"].items():
            revs = []
            if p.get("anchor"):
                a = p["anchor"]
                revs.append((parse_iso(a["timestamp"]), a["revid"], a.get("sha1"), a.get("size")))
            for r in p.get("window", []):
                revs.append((parse_iso(r["timestamp"]), r["revid"], r.get("sha1"), r.get("size")))
            revs = sorted(set(revs))
            self.pages[title] = {"ts": [r[0] for r in revs], "revs": revs, "missing": p.get("missing")}

    def has(self, title) -> bool:
        return title in self.pages and not self.pages[title]["missing"]

    def rev_at(self, title, t):
        p = self.pages.get(title)
        if p is None or not p["revs"]:
            return None
        i = bisect.bisect_right(p["ts"], t) - 1
        return p["revs"][i][1] if i >= 0 else None

    def rec_at(self, title, t):
        p = self.pages.get(title)
        if p is None or not p["revs"]:
            return None
        i = bisect.bisect_right(p["ts"], t) - 1
        return p["revs"][i] if i >= 0 else None

    def between(self, title, t0, t1):
        p = self.pages.get(title)
        if p is None:
            return []
        return [r for r in p["revs"] if t0 < r[0] <= t1]


def compare_terms(calls, rq, rq2, revs, diag):
    by_term = defaultdict(list)
    for c in calls:
        if c["term_known"]:
            by_term[c["term"]].append(c)
    rows = []
    for term, cs in by_term.items():
        now = rq.get(term)
        lats = [c for c in cs if c["system"] == "lats"]
        ab = [c for c in cs if c["system"] == "abmcts"]
        ab_ok = [c for c in ab if not c["error"]]
        r = {"term": term, "systems": "+".join(sorted({c["system"] for c in cs})), "n_lats": len(lats),
             "n_abmcts_ok": len(ab_ok), "excluded": ""}
        if term == "" or (not lats and not ab_ok):
            # '' : Search[] -> the tool raises (srsearch must be set), in July and now alike
            r["excluded"] = "july_error_output" if term == "" else "july_all_calls_errored"
            rows.append(r)
            continue
        good = lats + ab_ok
        r["t_july_first"] = min(c["t_start"] for c in good)
        r["t_july_last"] = max(c["t_start"] for c in good)
        if now is None or now.get("error"):
            r["excluded"] = "now_error: " + (now or {}).get("error", "not re-queried")[:80]
            rows.append(r)
            continue
        r["t_now"] = now["t_start"]
        now_obs = now["lats_obs"]
        r["now_kind"] = "list" if now.get("doc_title") is None else "page"
        r["now_title"] = now.get("doc_title")
        r["now_resolved_title"] = now.get("resolved_title")
        r["now_revid"] = now.get("content_revid")
        # ---- visible comparison
        vis_changed, vis_how, july_text, july_kind = None, "", None, None
        if lats:
            per_call = []
            for c in lats:
                steps_try = [c["steps"]] if c["steps"] else range(1, 16)
                per_call.append(any(lats_digest(now_obs, c["question"], s) == c["july_output_digest"]
                                    for s in steps_try))
            vis_changed = not all(per_call)
            r["lats_calls_matching_now"] = sum(per_call)
            vis_how = "lats_digest" + ("" if len(set(per_call)) == 1 else "_mixed")
            texts = [c["july_obs"] for c in lats if c["july_obs_status"] == "exact"]
            if texts:
                july_text = max(texts, key=len)
            elif all(per_call):
                july_text = now_obs  # digest-verified identical
        elif any(c["july_obs"] for c in ab_ok):
            july_text = max((c["july_obs"] for c in ab_ok if c["july_obs"]), key=len)
            vis_changed = norm(july_text) != norm(now_obs)
            vis_how = "abmcts_prompt_text"
        # ---- object comparison (AB-MCTS)
        obj_changed, july_obj = None, None
        if ab_ok:
            dig = {c["july_output_digest"] for c in ab_ok}
            july_obj = sorted(dig)[0]
            obj_changed = now.get("abmcts_output_digest") not in dig
            r["abmcts_july_digests"] = len(dig)
        if july_text is not None:
            july_kind = "list" if is_list_result(july_text) else "page"
        elif july_obj is not None:
            july_kind = "list" if july_obj == LIST_OBJECT_DIGEST else "page"
        elif vis_changed is not None and not vis_changed:
            july_kind = r["now_kind"]
        r.update(visible_cmp=vis_how, visible_changed=vis_changed, object_changed=obj_changed,
                 july_kind=july_kind or f"unknown(assumed {r['now_kind']})",
                 changed=vis_changed if vis_changed is not None else obj_changed,
                 july_text_known=july_text is not None)
        july_kind_eff = july_kind or r["now_kind"]
        r["july_kind_eff"] = july_kind_eff
        if july_text is not None:
            r["similarity"] = round(difflib.SequenceMatcher(None, norm(july_text), norm(now_obs)).ratio(), 3)
            r["july_head"] = norm(july_text)[:90]
        r["now_head"] = norm(now_obs)[:90]
        # ---- July page (resolution) and edits
        july_title = None
        d = diag.get(term, {})
        if d.get("july_title"):
            july_title, r["july_title_source"] = d["july_title"], "diagnose:" + d.get("match", "")
            r["resolution_changed"] = d.get("resolution_changed")
        elif d and july_kind_eff == "page":
            r["july_title_source"] = "diagnose:no_match"  # July page unknown
        elif july_kind_eff == "page" and r["now_kind"] == "page":
            july_title, r["july_title_source"] = r["now_title"], "assumed_same_as_now"
        r["july_title"] = july_title
        if july_title and revs.has(july_title):
            t0, t1 = r["t_july_first"], r["t_now"]
            rj, rn = revs.rec_at(july_title, t0), revs.rec_at(july_title, t1)
            betw = revs.between(july_title, t0, t1)
            r.update(rev_july=rj[1] if rj else None, rev_now_hist=rn[1] if rn else None,
                     n_revs_between=len(betw), edited=bool(betw),
                     net_revert=bool(betw) and rj is not None and rn is not None and rj[2] == rn[2])
            within = revs.between(july_title, r["t_july_first"], r["t_july_last"])
            r["n_revs_within_july_window"] = len(within)
        elif july_title:
            r["edited"] = None
            r["excluded"] = "no_revision_history"
        if july_title is None and r["now_kind"] == "page" and revs.has(r["now_title"]):
            # July page unknown: would a clock on the page it resolves to NOW have moved? (bound only)
            r["now_page_edited_since_july"] = bool(revs.between(r["now_title"], r["t_july_first"], r["t_now"]))
        # ---- category
        if july_kind_eff == "list" and r["now_kind"] == "list":
            cat = "list:" + ("changed" if r["changed"] else "unchanged")
        elif july_kind_eff == "list" or r["now_kind"] == "list":
            cat = "page<->list:" + ("changed" if r["changed"] else "unchanged")
        elif july_title is None:
            cat = ("changed" if r["changed"] else "unchanged") + "&july_page_unknown"
        elif r.get("edited") is None:
            cat = "page:edit-unknown:" + ("changed" if r["changed"] else "unchanged")
        else:
            cat = ("changed" if r["changed"] else "unchanged") + "&" + ("edited" if r["edited"] else "not_edited")
        r["category"] = cat
        # ---- short-term nondeterminism (pass2 vs pass1)
        n2 = rq2.get(term) if rq2 else None
        if n2 is not None and not n2.get("error"):
            r["pass2_visible_changed"] = norm(n2["lats_obs"]) != norm(now_obs)
            r["pass2_object_changed"] = n2.get("abmcts_output_digest") != now.get("abmcts_output_digest")
            r["pass2_dt_s"] = round(n2["t_start"] - now["t_start"], 1)
            r["pass2_title_changed"] = n2.get("doc_title") != now.get("doc_title")
        rows.append(r)
    return rows


def attribution(rows):
    inc = [r for r in rows if not r["excluded"]]
    cats = Counter(r["category"] for r in inc)
    order = ["changed&edited", "changed&not_edited", "unchanged&edited", "unchanged&not_edited",
             "changed&july_page_unknown", "list:changed", "list:unchanged", "page<->list:changed",
             "page<->list:unchanged"]
    out = []
    for k in order + sorted(set(cats) - set(order)):
        if cats.get(k):
            sub = [r for r in inc if r["category"] == k]
            out.append({"category": k, "queries": cats[k], "share": round(cats[k] / len(inc), 4),
                        "resolution_changed": sum(bool(r.get("resolution_changed")) for r in sub),
                        "net_revert": sum(bool(r.get("net_revert")) for r in sub),
                        "abmcts_object_changed": sum(bool(r.get("object_changed")) for r in sub),
                        "abmcts_object_compared": sum(r.get("object_changed") is not None for r in sub)})
    return out, inc


def build_streams(calls, term_rows, rq, revs):
    """Per system: list of Read (July calls in time order, then one now read per query)."""
    info = {r["term"]: r for r in term_rows if not r["excluded"]}
    streams = {}
    for system in ("lats", "abmcts"):
        reads = []
        cs = sorted((c for c in calls if c["system"] == system), key=lambda c: c["t_start"])
        for c in cs:
            if c["error"] or c["term"] == "":
                continue
            if c["term_known"] and c["term"] in info:
                ti = info[c["term"]]
                page = ti["july_title"] if ti["july_kind_eff"] == "page" else None
                if ti["july_kind_eff"] == "page" and page is None:
                    page = "?" + c["term"]  # July page unknown: no revision history -> never bumped
                if system == "lats":
                    if c["july_obs_status"] == "exact":
                        truth = "V:" + sha(norm(c["july_obs"]))
                    elif ti.get("visible_changed") is False:
                        truth = "V:" + sha(norm(rq[c["term"]]["lats_obs"]))
                    else:
                        truth = "V:july-unknown:" + c["term"]
                else:
                    truth = "O:" + c["july_output_digest"]
                reads.append(Read(t=c["t_start"], q=c["term"], page=page, truth=truth, phase="july"))
            elif not c["term_known"]:
                # AB-MCTS key whose text was not recovered: scope unknown -> GLOBAL (module default)
                reads.append(Read(t=c["t_start"], q="key:" + c["input_key_digest"], page="*",
                                  truth="O:" + c["july_output_digest"], phase="july"))
        july_terms = {r.q for r in reads}
        now_rows = sorted((rq[t] for t in july_terms if t in info), key=lambda x: x["t_start"])
        for n in now_rows:
            page = n.get("doc_title") if n.get("doc_title") else None
            truth = ("V:" + sha(norm(n["lats_obs"]))) if system == "lats" else ("O:" + n["abmcts_output_digest"])
            reads.append(Read(t=n["t_start"], q=n["term"], page=page, truth=truth, phase="now"))
        streams[system] = reads
    return streams


def run_policies(streams, revs):
    def rev_at(title, t):
        if title in (None, "*") or title.startswith("?"):
            return None
        return revs.rev_at(title, t)

    out = []
    for system, reads in streams.items():
        det = build_policies(TTLS, audits=[])
        for p in det:
            for r in reads:
                p.on_read(r, rev_at)
            for ph in ("july", "now", "_total"):
                out.append({"system": system, **p.summary(ph)})
        # audit policy: mean over seeds (common draws per seed)
        acc = defaultdict(lambda: defaultdict(list))
        name = None
        for seed in range(AUDIT_SEEDS):
            rng = random.Random(f"partA:{system}:{seed}")
            rs = [Read(r.t, r.q, r.page, r.truth, r.phase, rng.random()) for r in reads]
            p = build_policies([], audits=[(0.1, 0.02)])[-1]
            name = p.name
            for r in rs:
                p.on_read(r, rev_at)
            for ph in ("july", "now", "_total"):
                s = p.summary(ph)
                for k, v in s.items():
                    if isinstance(v, (int, float)):
                        acc[ph][k].append(v)
        for ph in ("july", "now", "_total"):
            row = {"system": system, "policy": name + f" (mean of {AUDIT_SEEDS} seeds)", "phase": ph}
            for k, vs in acc[ph].items():
                row[k] = round(sum(vs) / len(vs), 4)
            out.append(row)
    return out


def audit_0725(revs, terms):
    """Attribute the in-run live-audit mismatches of the July AB-MCTS probe runs (x2 evidence)."""
    res_dir = RAW_ROOT
    cand = {b2(stable_serialize({"task": "hotpotqa", "tool": "docstore_search",
                                  "input": {"term": t, "char_limit": None, "one_sentence": False,
                                            "top_k_results": 1}, "state_epoch": "immutable"})): t for t in terms}
    pages_for = json.loads((OUT / "diagnose.json").read_text(encoding="utf-8")).get("_audit_pages", {}) \
        if (OUT / "diagnose.json").exists() else {}
    # The recorder's mismatch = observe-mode repeat whose output digest differs from the key's FIRST
    # stored output in the run (commit does not overwrite; e.g. A,A,B(mm),A,B(mm)). We attribute each
    # flagged event: did any candidate page of the query get a revision between the first output
    # and this call? Does the key alternate between outputs (search/resolution flip)?
    rows = []
    for p in sorted(res_dir.glob("abmcts_probe*/hotpotqa/*/tool_events.jsonl")):
        ev = read_jsonl(p)
        first = {}
        distinct = defaultdict(list)
        for r in ev:
            if r["error"]:
                continue
            k = r["input_digest"]
            if k not in first:
                first[k] = (r["output_digest"], r["ts"], r["output_bytes"])
            if r["output_digest"] not in distinct[k]:
                distinct[k].append(r["output_digest"])
            if not r["mismatch"]:
                continue
            term = cand.get(k)
            titles = pages_for.get(term, []) if term else []
            t_first, t_cur = first[k][1], r["ts"]
            revs_in = []
            for ttl in titles:
                revs_in += [(ttl, iso(x[0]), x[1], x[3]) for x in revs.between(ttl, t_first, t_cur)]
            rows.append({"run": str(p.parent.relative_to(res_dir)), "date_utc": iso(r["ts"])[:10],
                         "t_first_output": iso(t_first), "t_call": iso(t_cur), "key": k[:12], "term": term or "?",
                         "bytes_first": first[k][2], "bytes_call": r["output_bytes"],
                         "distinct_outputs_so_far": len(distinct[k]),
                         "pages_checked": "|".join(titles), "revisions_in_interval": len(revs_in),
                         "revisions": ";".join(f"{a}@{b}#{c}({d}B)" for a, b, c, d in revs_in)})
    # key-level pattern: alternation = some output digest re-appears after a different one
    for p in sorted(res_dir.glob("abmcts_probe*/hotpotqa/*/tool_events.jsonl")):
        seq = defaultdict(list)
        for r in read_jsonl(p):
            if not r["error"]:
                seq[r["input_digest"]].append(r["output_digest"])
        run = str(p.parent.relative_to(res_dir))
        for row in rows:
            if row["run"] == run:
                s = seq[[k for k in seq if k.startswith(row["key"])][0]]
                runs_ = [d for i, d in enumerate(s) if i == 0 or s[i - 1] != d]
                row["key_alternates"] = len(runs_) > len(set(runs_))
                row["key_output_sequence"] = "".join(chr(65 + sorted(set(s), key=s.index).index(d)) for d in s)
    return rows


def main() -> None:
    calls = read_jsonl(stage("july_calls.jsonl"))
    rq = {r["term"]: r for r in read_jsonl(stage("requery_pass1.jsonl"))}
    rq2 = {r["term"]: r for r in read_jsonl(stage("requery_pass2.jsonl"))} if stage("requery_pass2.jsonl").exists() else {}
    revs = Revs(stage("revisions.json"))
    diag = json.loads((OUT / "diagnose.json").read_text(encoding="utf-8")) if (OUT / "diagnose.json").exists() else {}
    rows = compare_terms(calls, rq, rq2, revs, diag)
    fields = ["term", "systems", "n_lats", "n_abmcts_ok", "excluded", "category", "changed", "visible_cmp",
              "visible_changed", "object_changed", "july_kind", "july_kind_eff", "now_kind", "july_title", "july_title_source",
              "now_title", "now_resolved_title", "resolution_changed", "rev_july", "now_revid", "rev_now_hist", "n_revs_between",
              "edited", "net_revert", "now_page_edited_since_july", "n_revs_within_july_window", "lats_calls_matching_now", "abmcts_july_digests",
              "july_text_known", "similarity", "t_july_first", "t_july_last", "t_now", "pass2_visible_changed",
              "pass2_object_changed", "pass2_title_changed", "pass2_dt_s", "july_head", "now_head"]
    write_csv(OUT / "partA_terms.csv", rows, fields)
    attr, inc = attribution(rows)
    write_csv(OUT / "partA_attribution.csv", attr)

    streams = build_streams(calls, rows, rq, revs)
    pol = run_policies(streams, revs)
    write_csv(OUT / "partA_policies.csv", pol,
              ["system", "policy", "phase", "reads", "hits", "hit_rate", "stale", "stale_rate",
               "stale_per_1k_reads", "execs", "rev_checks", "bumps", "audits", "audit_detections",
               "demoted_classes"])
    a725 = audit_0725(revs, list(rq.keys()))
    write_csv(OUT / "partA_0725_audit.csv", a725)

    page_inc = [r for r in inc if r["category"] in
                ("changed&edited", "changed&not_edited", "unchanged&edited", "unchanged&not_edited")]
    summ = {
        "unique_queries_total": len(rows),
        "excluded": dict(Counter(r["excluded"] for r in rows if r["excluded"])),
        "compared": len(inc),
        "changed": sum(bool(r["changed"]) for r in inc),
        "changed_fraction": round(sum(bool(r["changed"]) for r in inc) / len(inc), 4) if inc else None,
        "visible_compared": sum(r["visible_changed"] is not None for r in inc),
        "visible_changed": sum(bool(r["visible_changed"]) for r in inc),
        "object_compared": sum(r["object_changed"] is not None for r in inc),
        "object_changed": sum(bool(r["object_changed"]) for r in inc),
        "compare_method": dict(Counter(r["visible_cmp"] or "object_only" for r in inc)),
        "july_page_unknown": {"queries": sum(r["category"] == "changed&july_page_unknown" for r in inc),
                              "now_page_edited_since_july": sum(bool(r.get("now_page_edited_since_july")) for r in inc
                                                                if r["category"] == "changed&july_page_unknown")},
        "page_queries": len(page_inc),
        "edited_page_queries": sum(bool(r.get("edited")) for r in page_inc),
        "attribution": {a["category"]: a["queries"] for a in attr},
        "pass2": {"compared": sum("pass2_visible_changed" in r for r in inc),
                  "visible_changed": sum(bool(r.get("pass2_visible_changed")) for r in inc),
                  "object_changed": sum(bool(r.get("pass2_object_changed")) for r in inc),
                  "title_changed": sum(bool(r.get("pass2_title_changed")) for r in inc)},
        "streams": {s: {"reads": len(v), "july": sum(r.phase == "july" for r in v),
                        "now": sum(r.phase == "now" for r in v)} for s, v in streams.items()},
        "audit_july_probe_mismatches": {
            "flagged": len(a725), "by_date": dict(Counter(r["date_utc"] for r in a725)),
            "by_term": dict(Counter(r["term"] for r in a725)),
            "with_revision_since_first_output": sum(r["revisions_in_interval"] > 0 for r in a725),
            "on_alternating_keys": sum(bool(r.get("key_alternates")) for r in a725)},
    }
    write_json(OUT / "partA_summary.json", summ)
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
