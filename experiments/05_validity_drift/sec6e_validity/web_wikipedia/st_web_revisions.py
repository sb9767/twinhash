#!/usr/bin/env python3
"""ST-web Part A.3 / B.1: MediaWiki revision histories of the pages the queries resolve to.

For every page title (the article each re-queried term resolves to now, the disambiguation
page behind 'No search results found.' results, plus --extra-titles for diagnostics) we fetch,
through the MediaWiki API (action=query&prop=revisions, formatversion=2):

  window   all revisions with timestamp in [now - 365 d, now]  (rvdir=older, rvlimit=max, continued)
  anchor   the revision current at 2026-07-20T00:00:00Z (rvstart=anchor, rvlimit=1), i.e. before every
           July capture used in this study (07-20, 07-25 and 07-26 runs)

rev_at(title, t) for any t >= anchor is then exact: the latest revision with timestamp <= t.
rvprop=ids|timestamp|size|sha1 (no user names). Raw responses are cached under raw/api/.

Run: ${PYTHON:-python} st_web_revisions.py [--offline] [--extra-titles "A|B"]
(--offline rebuilds from the recorded responses in RAW/rev1/st_web/raw/api and never opens a connection.)
Output: WORK/revisions.json, PROCESSED/sec6e_validity/web_wikipedia/calibration_pages.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_web_common import OUT, WORK, LOGS, stage, PoliteHTTP, read_jsonl, write_json, write_csv, iso, parse_iso  # noqa: E402

ANCHOR = "2026-07-20T00:00:00Z"
WINDOW_DAYS = 365.0
REVPROPS = "ids|timestamp|size|sha1"


def fetch_title(http: PoliteHTTP, title: str, now_iso: str, start_iso: str) -> dict:
    out = {"title": title, "resolved": None, "pageid": None, "missing": False, "window": [], "anchor": None,
           "window_start": start_iso, "window_end": now_iso, "n_requests": 0}
    cont = {}
    while True:
        js = http.get_json({"action": "query", "prop": "revisions", "titles": title, "redirects": 1,
                            "rvprop": REVPROPS, "rvlimit": "max", "rvdir": "older",
                            "rvstart": now_iso, "rvend": start_iso, **cont})
        out["n_requests"] += 1
        pages = js.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or pages[0].get("invalid"):
            out["missing"] = True
            return out
        pg = pages[0]
        out["resolved"], out["pageid"] = pg.get("title"), pg.get("pageid")
        out["window"].extend(pg.get("revisions", []))
        if "continue" in js and "rvcontinue" in js["continue"]:
            cont = {"rvcontinue": js["continue"]["rvcontinue"], "continue": js["continue"].get("continue", "||")}
        else:
            break
    out["window"].sort(key=lambda r: r["timestamp"])
    before = [r for r in out["window"] if r["timestamp"] <= ANCHOR]
    if before:  # the window already holds the revision current at the anchor
        out["anchor"] = before[-1]
        return out
    js = http.get_json({"action": "query", "prop": "revisions", "titles": title, "redirects": 1,
                        "rvprop": REVPROPS, "rvlimit": 1, "rvdir": "older", "rvstart": ANCHOR})
    out["n_requests"] += 1
    pages = js.get("query", {}).get("pages", [])
    if pages and pages[0].get("revisions"):
        out["anchor"] = pages[0]["revisions"][0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--extra-titles", default="", help="'|'-separated titles for diagnostics")
    ap.add_argument("--now", default="", help="window end (ISO Z); default: max re-query time rounded up to the hour")
    args = ap.parse_args()

    rq = read_jsonl(stage("requery_pass1.jsonl"))
    titles = []
    for r in rq:
        for t in (r.get("resolved_title"), r.get("disambiguation_title")):
            if t and t not in titles:
                titles.append(t)
    extra = [t.strip() for t in args.extra_titles.split("|")]
    if (OUT / "diagnose.json").exists():  # July pages of resolution changes + audit candidate pages
        dg = json.loads((OUT / "diagnose.json").read_text(encoding="utf-8"))
        extra += [v["july_title"] for k, v in dg.items() if k != "_audit_pages" and v.get("july_title")]
        extra += [t for ts in dg.get("_audit_pages", {}).values() for t in ts]
    for t in extra:
        if t and t not in titles:
            titles.append(t)
    if args.now:
        now_iso = args.now
    else:
        t_max = max(r["t_end"] for r in rq)
        now_iso = iso((int(t_max) // 3600 + 1) * 3600)
    start_iso = iso(parse_iso(now_iso) - WINDOW_DAYS * 86400)

    prev = {}
    if stage("revisions.json").exists():
        old = json.loads(stage("revisions.json").read_text(encoding="utf-8"))
        if old.get("window_end") == now_iso:
            prev = old["pages"]
    http = PoliteHTTP("api", offline=args.offline, log_path=LOGS / "http_api.log")
    pages = {}
    t0 = time.time()
    for i, t in enumerate(titles):
        pages[t] = prev.get(t) or fetch_title(http, t, now_iso, start_iso)
        p = pages[t]
        print(f"{i + 1:3d}/{len(titles)} {t!r}: window={len(p['window'])} anchor={p['anchor'] and p['anchor']['revid']}"
              f" missing={p['missing']} ({time.time() - t0:.0f}s)", flush=True)
    write_json(WORK / "revisions.json", {"window_start": start_iso, "window_end": now_iso, "anchor": ANCHOR,
                                        "rvprop": REVPROPS, "pages": pages, "http": http.stats})
    rows = []
    for t, p in pages.items():
        n = len(p["window"])
        rows.append({"title": t, "resolved": p["resolved"], "pageid": p["pageid"], "missing": p["missing"],
                     "edits_365d": n, "edits_per_day": n / WINDOW_DAYS,
                     "first_edit_in_window": p["window"][0]["timestamp"] if n else "",
                     "last_edit_in_window": p["window"][-1]["timestamp"] if n else "",
                     "anchor_revid": p["anchor"]["revid"] if p["anchor"] else "",
                     "anchor_ts": p["anchor"]["timestamp"] if p["anchor"] else ""})
    write_csv(OUT / "calibration_pages.csv", rows)
    print(json.dumps({"titles": len(titles), "window": [start_iso, now_iso], "http": http.stats}, indent=1))


if __name__ == "__main__":
    main()
