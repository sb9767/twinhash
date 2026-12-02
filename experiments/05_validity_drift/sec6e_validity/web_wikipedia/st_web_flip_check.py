#!/usr/bin/env python3
"""Repeat list=search (the tool's search request) and generator=search (the hit-time check) 4x each,
2 s apart, for the terms where check and tool resolved to different articles in check_cost.csv.
Shows whether the difference is a check defect or search nondeterminism. Run under the AgentBench venv.
Output (stdout, one JSON per term) was saved to RAW/rev1/st_web/flip_check.jsonl."""
import time, requests, json
UA = "TwinHash-study/0.1 (research replay)"
API = "https://en.wikipedia.org/w/api.php"
S = requests.Session()
last = [0.0]
def get(params):
    for attempt in range(6):
        w = last[0] + 2.0 - time.time()
        if w > 0: time.sleep(w)
        r = S.get(API, params=params, headers={"User-Agent": UA}, timeout=30); last[0] = time.time()
        if r.status_code == 200: return r.json()
        time.sleep(5 * (attempt + 1))
    return {}
terms = ["Kiss & Tell (1997) full cast", "science fantasy young adult series first person enslaved worlds",
         "science fiction YA series first person enslaved worlds companion books", "Scott Derrickson"]
for t in terms:
    lst, gen = [], []
    for i in range(4):
        j = get({"action": "query", "list": "search", "srsearch": t, "srlimit": 1, "srprop": "", "format": "json"})
        lst.append((j.get("query", {}).get("search") or [{}])[0].get("title"))
        j = get({"action": "query", "generator": "search", "gsrsearch": t, "gsrlimit": 1, "prop": "info", "format": "json"})
        pages = (j.get("query") or {}).get("pages") or {}
        gen.append(next(iter(pages.values()), {}).get("title") if pages else None)
    print(json.dumps({"term": t, "list_search": lst, "generator_search": gen}, ensure_ascii=False))
