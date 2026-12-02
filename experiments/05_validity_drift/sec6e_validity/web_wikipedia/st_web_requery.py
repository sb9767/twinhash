#!/usr/bin/env python3
"""ST-web Part A.2: re-issue every unique July query NOW through the official code path.

Code path (unchanged): AgentBench src/tools/hotpotqa_tools/wikipedia.py DocstoreExplorer.search
-> langchain_community WikipediaAPIWrapper(top_k_results=1).load -> wikipedia (PyPI 1.4.0)
search()/page() -> wikipedia._wiki_request -> requests.get. This is the path both LATS
(HotpotWikiEnv._search) and AB-MCTS (patched DocstoreExplorer.search) used in July (capture.log
shows the wikipedia package's DisambiguationError parser warning; the scraper class Wikipedia/
asearch() is not on this path).

Only the transport is replaced: wikipedia.wikipedia.requests -> PoliteHTTP (User-Agent
"TwinHash-study/0.1 (research replay)", >= 1 s between requests, http->https, raw
response cache under raw/requery_<pass>/, no personal info). Must run under the AgentBench venv
(same langchain_community / wikipedia / langchain_core versions as the July capture):

  python st_web_requery.py --pass-name pass1
  (--offline: rebuild from the raw cache only)

Per term it records the result string, the LATS env observation (result.strip() or
'No search results found for <term>.'), the AB-MCTS cached-object digest (same recorder
serializer: trace_utils.stable_serialize({"result", "document"}) -> BLAKE2b-128), and what the
API said about the page it resolved to (search top title, redirect, disambiguation, pageid,
lastrevid, content revid, touched).

Output: WORK/requery_<pass>.jsonl (+ logs/requery_<pass>.log); the recording is RAW/rev1/st_web/requery_*.jsonl
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from st_web_common import (WORK, LOGS, AB_ROOT, UA, RAW, stage, PoliteHTTP, read_csv, write_jsonl, iso)  # noqa: E402

sys.path.insert(0, str(AB_ROOT))
sys.path.insert(0, str(AB_ROOT / "scripts"))


def b2(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).hexdigest()


class RequestsShim:
    """Stands in for the `requests` module inside wikipedia.wikipedia (only .get is used)."""

    def __init__(self, http: PoliteHTTP):
        self.http = http

    def get(self, url, params=None, headers=None, **kw):
        return self.http.get(url, params=params, headers=headers)


def describe_trail(trail: list[dict], raw_dir: Path) -> dict:
    """Summarize the API responses of one search() call (from the raw cache files)."""
    d = {"n_requests": len(trail), "n_network": sum(not t["cache"] for t in trail),
         "statuses": [t["status"] for t in trail], "search_titles": None, "redirect_to": None,
         "resolved_title": None, "pageid": None, "lastrevid": None, "touched": None, "length": None,
         "disambiguation": False, "content_revid": None, "content_parentid": None,
         "fetched_at": [t["fetched_at"] for t in trail], "raw_files": [t["raw"] for t in trail]}
    for t in trail:
        if not t["raw"]:
            continue
        rec = json.loads((raw_dir / t["raw"]).read_text(encoding="utf-8"))
        try:
            js = json.loads(rec["text"])
        except Exception:
            continue
        p = t["params"]
        q = js.get("query", {})
        if p.get("list") == "search":
            d["search_titles"] = [x["title"] for x in q.get("search", [])]
        elif p.get("prop") == "info|pageprops":
            if q.get("redirects"):
                d["redirect_to"] = q["redirects"][0]["to"]
            for pid, pg in q.get("pages", {}).items():
                if "missing" in pg:
                    continue
                if "pageprops" in pg and "disambiguation" in pg["pageprops"]:
                    d["disambiguation"] = True
                    d["disambiguation_title"] = pg.get("title")
                    d["disambiguation_lastrevid"] = pg.get("lastrevid")
                else:
                    d.update(resolved_title=pg.get("title"), pageid=pg.get("pageid"),
                             lastrevid=pg.get("lastrevid"), touched=pg.get("touched"), length=pg.get("length"))
        elif p.get("prop") == "extracts|revisions":
            for pid, pg in q.get("pages", {}).items():
                revs = pg.get("revisions") or []
                if revs:
                    d["content_revid"] = revs[0].get("revid")
                    d["content_parentid"] = revs[0].get("parentid")
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass-name", default="pass1")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import wikipedia as wiki_pkg  # PyPI package used by WikipediaAPIWrapper
    import wikipedia.wikipedia as wiki_mod
    from src.tools.hotpotqa_tools.wikipedia import DocstoreExplorer
    from oit.trace_utils import stable_serialize

    ns = f"requery_{args.pass_name}"
    log_path = LOGS / f"requery_{args.pass_name}.log"
    http = PoliteHTTP(ns, offline=args.offline, log_path=LOGS / f"http_{ns}.log")
    wiki_mod.requests = RequestsShim(http)
    wiki_pkg.set_user_agent(UA)

    terms = [r["term"] for r in read_csv(stage("july_unique.csv"))]
    if args.limit:
        terms = terms[: args.limit]
    rows = []
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"== {time.strftime('%Y-%m-%d %H:%M:%S')} pass={args.pass_name} terms={len(terms)} offline={args.offline}\n")
        for i, term in enumerate(terms):
            http.reset_trail()
            explorer = DocstoreExplorer()  # fresh explorer per query, as a fresh env would have
            t0 = time.time()
            err, result = "", None
            try:
                result = explorer.search(term)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                log.write(traceback.format_exc(limit=3) + "\n")
            t1 = time.time()
            doc = explorer.document if not err else None
            info = describe_trail(http.trail, RAW / ns)
            # as-of time of the observation = when its responses were fetched (raw cache), so an
            # --offline rebuild reproduces the same timestamps
            fetched = [t["fetched_at"] for t in http.trail]
            if fetched:
                t0, t1 = min(fetched), max(fetched)
            row = {"pass": args.pass_name, "i": i, "term": term, "t_start": t0, "t_end": t1,
                   "t_start_iso": iso(t0), "error": err, "result": result,
                   "input_key_digest": b2(stable_serialize({
                       "task": "hotpotqa", "tool": "docstore_search",
                       "input": {"term": str(term), "char_limit": explorer.char_limit,
                                 "one_sentence": bool(explorer.one_sentence),
                                 "top_k_results": getattr(explorer.docstore, "top_k_results", None)},
                       "state_epoch": "immutable"}))}
            if not err:
                text = result.strip() if isinstance(result, str) else str(result)
                row["lats_obs"] = text if text else f"No search results found for {term}."
                row["abmcts_output_digest"] = b2(stable_serialize({"result": result, "document": copy.deepcopy(doc)}))
                row["doc_title"] = doc.metadata.get("title") if doc is not None else None
                row["doc_source"] = doc.metadata.get("source") if doc is not None else None
                row["doc_page_content_len"] = len(doc.page_content) if doc is not None else None
                row["doc_page_content"] = doc.page_content if doc is not None else None
                row["doc_summary"] = doc.metadata.get("summary") if doc is not None else None
            row.update(info)
            rows.append(row)
            log.write(f"{i:3d} {iso(t0)} {t1 - t0:5.1f}s net={info['n_network']} err={err[:60]!r} "
                      f"title={row.get('doc_title')!r} rev={info['content_revid']} term={term!r}\n")
            log.flush()
    write_jsonl(WORK / f"requery_{args.pass_name}.jsonl", rows)
    print(json.dumps({"pass": args.pass_name, "terms": len(rows), "errors": sum(bool(r["error"]) for r in rows),
                      "http": http.stats}, indent=1))


if __name__ == "__main__":
    main()
