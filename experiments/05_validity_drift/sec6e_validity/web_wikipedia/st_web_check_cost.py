#!/usr/bin/env python3
"""Cost of a hit-time version check vs the full Wikipedia search tool (live, small sample).

Full tool = the official path used in July (AgentBench DocstoreExplorer.search ->
langchain_community WikipediaAPIWrapper(top_k_results=1).load -> wikipedia 1.4.0), i.e.
search + page info + content + summary requests plus client-side processing.
Check = one request that returns the page the search resolves to and its versions:
  action=query&generator=search&gsrsearch=<q>&gsrlimit=1&prop=info  (pageid, title, lastrevid, touched)

Politeness as in st_web_requery.py: UA header, >= 1 s between requests. The spacing sleep is
excluded from every latency; nothing is cached, so each number is a real network round trip.
Also records whether the check resolves to the same article as the tool (it must, to be a valid
check of the tool's search step).

Run under the AgentBench venv:
  python st_web_check_cost.py --n 25
Output: WORK/check_cost.csv, check_cost_summary.json; the recording is RAW/rev1/st_web/check_cost*
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from st_web_common import WORK, AB_ROOT, UA, stage, read_csv  # noqa: E402

sys.path.insert(0, str(AB_ROOT))
sys.path.insert(0, str(AB_ROOT / "scripts"))

API = "https://en.wikipedia.org/w/api.php"
MIN_INTERVAL_S = 2.0


class TimedHTTP:
    """requests.get stand-in: >= 1 s spacing (not timed), per-request latency recorded."""

    def __init__(self):
        import requests
        self.session = requests.Session()
        self.last = 0.0
        self.trail: list[float] = []
        self.slept = 0.0
        self.retries = 0

    def get(self, url, params=None, headers=None, **kw):
        """One logical GET. Retries 429/5xx with backoff; only the successful attempt is timed,
        spacing and backoff sleeps go to self.slept (excluded from every latency)."""
        if url.startswith("http://"):
            url = "https://" + url[len("http://"):]
        h = dict(headers or {})
        h["User-Agent"] = UA
        for attempt in range(6):
            wait = self.last + MIN_INTERVAL_S - time.time()
            if wait > 0:
                time.sleep(wait)
                self.slept += wait
            t0 = time.perf_counter()
            r = self.session.get(url, params=params, headers=h, timeout=30)
            dt = time.perf_counter() - t0
            self.last = time.time()
            if r.status_code == 200:
                self.trail.append(dt)
                return r
            self.retries += 1
            self.slept += dt                      # a failed attempt is not part of the tool's cost
            back = 5.0 * (attempt + 1)
            time.sleep(back)
            self.slept += back
        self.trail.append(dt)
        return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    args = ap.parse_args()

    import wikipedia as wiki_pkg
    import wikipedia.wikipedia as wiki_mod
    from src.tools.hotpotqa_tools.wikipedia import DocstoreExplorer

    http = TimedHTTP()
    wiki_mod.requests = http
    wiki_pkg.set_user_agent(UA)

    terms = [r["term"] for r in read_csv(stage("july_unique.csv"))]
    step = max(1, len(terms) // args.n)
    sample = terms[::step][: args.n]

    rows = []
    for term in sample:
        # check: one request
        http.trail = []
        r = http.get(API, params={"action": "query", "generator": "search", "gsrsearch": term,
                                  "gsrlimit": 1, "prop": "info", "format": "json"})
        check_s = http.trail[-1]
        pages = (r.json().get("query") or {}).get("pages") or {}
        page = next(iter(pages.values()), {}) if pages else {}
        check_title = page.get("title")
        # full tool: official path
        http.trail = []
        http.slept = 0.0
        explorer = DocstoreExplorer()
        t0 = time.perf_counter()
        err = ""
        try:
            explorer.search(term)
        except Exception as exc:  # recorded, not fatal
            err = f"{type(exc).__name__}: {exc}"[:200]
        wall = time.perf_counter() - t0
        net = sum(http.trail)
        n_req = len(http.trail)
        tool_s = wall - http.slept          # network + client processing, spacing sleeps excluded
        doc = getattr(explorer, "document", None)
        tool_title = (doc.metadata.get("title") if doc is not None and getattr(doc, "metadata", None) else None)
        rows.append({"term": term, "check_s": round(check_s, 4), "check_title": check_title,
                     "tool_s": round(tool_s, 4), "tool_net_s": round(net, 4), "tool_requests": n_req,
                     "tool_title": tool_title, "same_article": (check_title == tool_title) if tool_title else "",
                     "error": err})
        print(f"{term[:40]:40s} check {check_s:6.3f}s  tool {tool_s:6.3f}s ({n_req} req)  "
              f"{check_title!s:30.30s} | {tool_title!s:30.30s}", flush=True)

    with open(WORK / "check_cost.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ok = [x for x in rows if not x["error"]]
    med = lambda v: statistics.median(v) if v else float("nan")
    summ = {
        "n": len(rows), "n_ok": len(ok),
        "check_s_median": med([x["check_s"] for x in ok]),
        "tool_s_median": med([x["tool_s"] for x in ok]),
        "tool_requests_median": med([x["tool_requests"] for x in ok]),
        "check_over_tool_median_of_ratios": med([x["check_s"] / x["tool_s"] for x in ok if x["tool_s"] > 0]),
        "same_article": sum(1 for x in ok if x["same_article"] is True),
        "different_article": [x["term"] for x in ok if x["same_article"] is False],
        "no_tool_article": sum(1 for x in ok if x["same_article"] == ""),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (WORK / "check_cost_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
