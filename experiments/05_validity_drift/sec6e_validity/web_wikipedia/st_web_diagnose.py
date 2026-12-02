#!/usr/bin/env python3
"""ST-web Part A diagnostics (network, cached under raw/diagnose/): which page did the July
output come from, for every query whose output changed?

The tool's observation is the article's lead section (verified: the API's exintro plain-text
extract equals content.split("\\n\\n")[0] on 23/23 pages of the re-query). For each changed query
we fetch list=search (srlimit=5) for the term now plus the current lead of those titles and of
the title it resolves to now, and match the July output:
  exact     current lead == July text (normalized): July page found, unedited since July
  digest    (July text never appeared in a prompt) the LATS recorder digest of the July env step
            rebuilt with a candidate's current lead matches: July page found, unedited since July
  prefix100 / prefix40  same first 100 / 40 characters: same article, lead edited since July
  similarX  best candidate with difflib ratio X >= 0.6 (lead edited near its start)
July page != page it resolves to now  ->  resolution change (search ranking), which no
page-revision clock can signal. No match -> July page unknown.
Also: candidate pages of the July AB-MCTS probe keys flagged by the live audit (top-3 search now).

Run after a first st_web_partA.py pass (reads partA_terms.csv); then re-run st_web_revisions.py
(it picks up the titles listed here) and st_web_partA.py.
Output: PROCESSED/sec6e_validity/web_wikipedia/diagnose.json
(--offline rebuilds from the recorded responses in RAW/rev1/st_web/raw/diagnose.)
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_web_common import OUT, LOGS, stage, PoliteHTTP, norm, read_csv, read_jsonl, write_json  # noqa: E402

from oit.trace_utils import stable_serialize  # noqa: E402

AUDIT_TERMS = ["Kiss and Tell (film)", "Annie Morton"]  # keys flagged by the July probe audit (recovered)
SIMILAR_MIN = 0.6


def b2(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).hexdigest()


def search_titles(http, term, n):
    js = http.get_json({"action": "query", "list": "search", "srsearch": term, "srlimit": n, "srprop": ""})
    return [x["title"] for x in js.get("query", {}).get("search", [])]


def leads(http, titles):
    if not titles:
        return {}
    js = http.get_json({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                        "exlimit": "max", "redirects": 1, "titles": "|".join(titles)})
    q = js.get("query", {})
    alias = {r["from"]: r["to"] for r in q.get("redirects", [])}
    alias.update({r["from"]: r["to"] for r in q.get("normalized", [])})
    got = {p["title"]: p.get("extract", "") for p in q.get("pages", []) if not p.get("missing")}
    for a, b in list(alias.items()):
        if b in got:
            got.setdefault(a, got[b])
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    http = PoliteHTTP("diagnose", offline=args.offline, log_path=LOGS / "http_diagnose.log")
    rows = read_csv(OUT / "partA_terms.csv")
    july_text, july_digests = {}, defaultdict(list)
    for c in read_jsonl(stage("july_calls.jsonl")):
        if c.get("july_obs") and c["july_obs_status"] in ("exact", "prompt_text+digest"):
            july_text.setdefault(c["term"], c["july_obs"])
        if c["system"] == "lats" and c["july_output_digest"]:
            july_digests[c["term"]].append((c["july_output_digest"], c["question"], c["steps"]))
    out = {}
    for r in rows:
        if r["excluded"] or r["changed"] != "True":
            continue
        term = r["term"]
        cands = search_titles(http, term, 5)
        if r.get("now_title") and r["now_title"] not in cands:
            cands.append(r["now_title"])
        ld = leads(http, cands)
        match, how = None, ""
        if term in july_text:
            jt = norm(july_text[term])
            for tier, n in (("exact", None), ("prefix100", 100), ("prefix40", 40)):
                for t in cands:
                    lt = norm(ld.get(t, ""))
                    if lt and ((n is None and lt == jt) or (n is not None and lt[:n] == jt[:n])):
                        match, how = t, tier
                        break
                if match:
                    break
            if match is None:  # lead edited near its start: best candidate by text similarity
                best = max(((difflib.SequenceMatcher(None, jt, norm(ld.get(t, ""))).ratio(), t) for t in cands
                            if ld.get(t)), default=(0.0, None))
                if best[0] >= SIMILAR_MIN:
                    match, how = best[1], f"similar{best[0]:.2f}"
        elif july_digests.get(term):
            for t in cands:
                lead = ld.get(t, "").strip()
                if not lead:
                    continue
                for dig, q, steps in july_digests[term]:
                    for s in ([steps] if steps else range(1, 16)):
                        if b2(stable_serialize({"obs": lead, "reward": 0, "done": False,
                                                "info": {"steps": s, "answer": None, "question": q}})) == dig:
                            match, how = t, "digest"
                            break
                    if match:
                        break
                if match:
                    break
        out[term] = {"july_title": match, "match": how, "now_title": r.get("now_title"), "candidates": cands,
                     "july_text_known": term in july_text,
                     "resolution_changed": (match != r.get("now_title")) if match else None}
        print(f"{term!r}: now={r.get('now_title')!r} july={match!r} ({how})", flush=True)
    audit_pages = {}
    for term in AUDIT_TERMS:
        ts = search_titles(http, term, 3)
        if term in out and out[term]["july_title"] and out[term]["july_title"] not in ts:
            ts.append(out[term]["july_title"])
        audit_pages[term] = ts
    out["_audit_pages"] = audit_pages
    write_json(OUT / "diagnose.json", out)
    print(json.dumps({"diagnosed": len(out) - 1, "audit_pages": audit_pages, "http": http.stats}, indent=1))


if __name__ == "__main__":
    main()
