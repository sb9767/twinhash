#!/usr/bin/env python3
"""Shared helpers for the ST-web study: tool-output reuse validity on live Wikipedia.

Used by st_web_extract.py (July traces), st_web_requery.py (re-issue queries NOW through the
official DocstoreExplorer.search path; runs under the AgentBench venv), st_web_revisions.py
(MediaWiki revision histories), st_web_partA.py (real-change attribution + clock policies) and
st_web_sim.py (calibrated sweep). Stdlib + requests only, so both interpreters can import it.

Every HTTP response we fetch is cached raw under RAW/rev1/st_web/raw/<namespace>/
so reruns do not touch the network (pass offline=True to forbid network entirely).
Politeness: >= 1.0 s between any two requests of this process, descriptive User-Agent,
no personal information in requests.

Locations:
  OUT    PROCESSED/sec6e_validity/web_wikipedia: the summaries the paper cites.
  STAGE  RAW/rev1/st_web: the recording (raw HTTP cache, requery_pass*.jsonl, revisions.json, july_*).
  WORK   TEMP/st_web_work: intermediates a rerun writes. stage(name) prefers WORK over STAGE, so a
         rerun reads its own products and the recording is never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # experiments/
from common.paths import PROCESSED, RAW as RAW_ROOT, TEMP, THIRD_PARTY  # noqa: E402

OUT = PROCESSED / "sec6e_validity" / "web_wikipedia"
STAGE = RAW_ROOT / "rev1" / "st_web"
WORK = TEMP / "st_web_work"
RAW = STAGE / "raw"
LOGS = WORK / "logs"
TRACE_DIR = RAW_ROOT / "llm_trace_replay"
AB_ROOT = THIRD_PARTY / "AgentBench"

UA = "TwinHash-study/0.1 (research replay)"
API = "https://en.wikipedia.org/w/api.php"
MIN_INTERVAL_S = 1.0
THROTTLED_INTERVAL_S = 4.0

TOOL = "docstore_search"
# The tool-version component of the key: official tool file + the library versions that were
# installed in the AgentBench venv for the July capture and for the re-query (unchanged).
TOOL_VERSION = "AgentBench/src/tools/hotpotqa_tools/wikipedia.py:DocstoreExplorer.search;" \
               "langchain_community=0.4.1;wikipedia=1.4.0;top_k_results=1"
SITE_SCOPE = "web:en.wikipedia.org"
NO_RESULT = "No search results found."


def stage(name: str) -> Path:
    """Recorded intermediate `name`: this run's own product if there is one, else the recording."""
    p = WORK / name
    return p if p.exists() else STAGE / name


def page_scope(title: str) -> str:
    """Scope of one resolved article. '/' in titles (e.g. '2014 S/S') is escaped so it does
    not create a spurious hierarchy level in state_epoch.ancestors()."""
    return SITE_SCOPE + "/wiki/" + title.replace(" ", "_").replace("/", "%2F")


def norm(text: Optional[str]) -> str:
    """Normalized output for comparisons: NFC + whitespace runs collapsed + strip."""
    if text is None:
        return ""
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def sha(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def is_list_result(obs: Optional[str]) -> bool:
    """Outputs that do not come from one resolved article. In this code path
    (WikipediaAPIWrapper, top_k_results=1) that is 'No search results found.': zero search hits,
    or the top hit is a disambiguation page / missing page. LATS's env turns an empty result into
    'No search results found for <entity>.'."""
    o = norm(obs)
    return o == NO_RESULT or (o.startswith("No search results found for ") and o.endswith("."))


def iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def parse_iso(s: str) -> float:
    import calendar
    return float(calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=False), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fields: Optional[list[str]] = None) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def read_csv(path: Path) -> list[dict]:
    import csv
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class FakeResponse:
    """Minimal requests.Response stand-in rebuilt from a raw cache record."""

    def __init__(self, rec: dict):
        self.status_code = rec["status"]
        self.text = rec["text"]
        self.url = rec.get("final_url", rec["url"])
        self.from_cache = rec.get("_from_cache", False)

    def json(self):
        return json.loads(self.text)


class PoliteHTTP:
    """GET with raw-response cache, >= MIN_INTERVAL_S spacing, UA header, bounded retries.

    Only HTTP 200 responses are cached; failures are logged and returned (not cached), so a
    later run retries them. offline=True raises on any cache miss.
    """

    _last_request = 0.0  # shared by all instances of this process
    _interval = MIN_INTERVAL_S  # raised to THROTTLED_INTERVAL_S after the first HTTP 429

    def __init__(self, namespace: str, offline: bool = False, log_path: Optional[Path] = None,
                 max_attempts: int = 5):
        self.dir = RAW / namespace
        self.dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.log_path = log_path or (LOGS / f"http_{namespace.replace('/', '_')}.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_attempts = max_attempts
        self.stats = {"cache_hits": 0, "network_requests": 0, "failures": 0}
        self.trail: list[dict] = []  # requests made since the last reset_trail()

    @staticmethod
    def cache_key(url: str, params: Optional[dict]) -> str:
        items = sorted((str(k), str(v)) for k, v in (params or {}).items())
        return hashlib.sha1(json.dumps([url, items]).encode("utf-8")).hexdigest()

    def reset_trail(self) -> None:
        self.trail = []

    def _log(self, msg: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg + "\n")

    def get(self, url: str, params: Optional[dict] = None, headers: Optional[dict] = None,
            **_ignored) -> FakeResponse:
        import requests

        if url.startswith("http://"):  # the wikipedia package uses http://; same content, no 301 hop
            url = "https://" + url[len("http://"):]
        params = dict(params or {})
        key = self.cache_key(url, params)
        path = self.dir / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            rec["_from_cache"] = True
            self.stats["cache_hits"] += 1
            self.trail.append({"params": params, "status": rec["status"], "cache": True,
                               "fetched_at": rec["fetched_at"], "raw": path.name})
            return FakeResponse(rec)
        if self.offline:
            raise RuntimeError(f"offline mode: cache miss for {url} {params}")
        hdrs = {"User-Agent": UA, "Accept-Encoding": "gzip"}
        rec = None
        for attempt in range(1, self.max_attempts + 1):
            wait = PoliteHTTP._last_request + PoliteHTTP._interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            t0 = time.time()
            PoliteHTTP._last_request = time.monotonic()
            self.stats["network_requests"] += 1
            try:
                r = requests.get(url, params=params, headers=hdrs, timeout=30)
                rec = {"url": url, "params": params, "status": r.status_code, "final_url": r.url,
                       "fetched_at": t0, "elapsed_s": round(time.time() - t0, 3), "text": r.text,
                       "headers": {k: r.headers.get(k) for k in ("date", "age", "x-cache", "retry-after",
                                                                   "content-type", "last-modified")}}
                self._log(f"GET {r.status_code} {round(time.time() - t0, 3)}s {json.dumps(params, ensure_ascii=False)[:300]}")
                if r.status_code == 200:
                    break
                if r.status_code == 429:  # server throttle observed at ~15 req/min: slow down for good
                    PoliteHTTP._interval = max(PoliteHTTP._interval, THROTTLED_INTERVAL_S)
                ra = r.headers.get("retry-after")
                delay = float(ra) if ra and ra.isdigit() else 5.0 * attempt
            except Exception as exc:  # network failure: report honestly, retry a few times
                rec = {"url": url, "params": params, "status": -1, "fetched_at": t0,
                       "elapsed_s": round(time.time() - t0, 3), "text": "",
                       "error": f"{type(exc).__name__}: {exc}"}
                self._log(f"GET FAILED {type(exc).__name__}: {exc} {json.dumps(params, ensure_ascii=False)[:300]}")
                delay = 5.0 * attempt
            if attempt < self.max_attempts:
                time.sleep(delay)
        assert rec is not None
        if rec["status"] == 200:
            path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        else:
            self.stats["failures"] += 1
        self.trail.append({"params": params, "status": rec["status"], "cache": False,
                           "fetched_at": rec["fetched_at"], "raw": path.name if rec["status"] == 200 else "",
                           "error": rec.get("error", "")})
        rec["_from_cache"] = False
        return FakeResponse(rec)

    def get_json(self, params: dict, url: str = API) -> dict:
        p = {"format": "json", "formatversion": "2", **params}
        r = self.get(url, params=p)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code} for {p}")
        return r.json()


def poisson_times(rng, rate_per_s: float, t0: float, t1: float) -> list[float]:
    """Event times of a homogeneous Poisson process on [t0, t1)."""
    out: list[float] = []
    if rate_per_s <= 0 or t1 <= t0:
        return out
    t = t0
    while True:
        t += rng.expovariate(rate_per_s)
        if t >= t1:
            return out
        out.append(t)


def mean_sd(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
