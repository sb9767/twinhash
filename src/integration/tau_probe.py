#!/usr/bin/env python3
"""tau-bench live E2E probe: adds a tool memoizer (OIT semantics) onto the
live tau wiring, producing baseline (observe) / joint (memoize) pairs.

Goal: tau-bench's gpu/total x time/energy E2E pairs.
  - observe : runs every tool for real, only counts the would-be hit of a
    repeat read (baseline arm)
  - memoize : serves a verifiable repeat read from its stored response
    (skips re-execution) (joint arm)
T0 (the response cache) is handled outside this process, by a separate
proxy (oit/response_proxy.py) -- the orchestrator brings up the
T0_CACHE=off/on proxy per arm.

Semantics match the offline tool-reuse replay:
  - after a write tool (TAU_WRITE_TOOLS below) runs, per-run epoch += 1
  - read key = blake2b128(env, tool, canonical kwargs, epoch)
  - output fp = blake2b128(whitespace-normalized observation string) --
    under observe, a repeat read's verified verdict comes from whether its
    fp still matches
  - the respond (user simulator) action is not a tool -- left untouched
    (its time is counted separately)

env vars: TAU_ENV, TAU_TASK_IDS, TAU_MODEL, TAU_LOG_DIR,
TAU_PROBE_MODE(observe|memoize), TAU_EVENTS_JSONL, TAU_RESULTS_CSV.
OPENAI_API_BASE points at the proxy/SGLang.

The original epoch was ONE process-wide write counter, never reset across
tasks, even though tau_bench.run() gives every task its own fresh env
(fresh DB from data_load_func()) and Env.calculate_reward() reloads that
same pristine DB and *replays* the task's own gold actions through this
same patched Env.step (tau_bench/envs/base.py:78-88 reset, 124-136
calculate_reward; tau_bench/run.py:67-80 one isolated_env per task). One
epoch value could then name two different DB states -- a post-write entry
from task T (or T's own reward-phase replay) could be served to task T+1
(or to T's own reward phase) at a coinciding epoch, and legitimate
cross-task sharing of PRISTINE (pre-write) reads was lost too, since they
were keyed at whatever epoch the process had accumulated instead of a
shared epoch-0. Measured on the retail domain: 2/146 served reads were
stale, 1 agent-visible, with the reward unchanged either way.

Fixed here (keeps the paper's rule -- cross-task sharing only for epoch-0,
i.e. reads of the pristine task DB): ToolMemo.begin_task() resets the epoch
to 0 at every task boundary (Env.reset, the only place a task's own episode
actually starts -- tau_bench.agents.chat_react_agent.ChatReActAgent.solve
calls it right before its action loop); ToolMemo.key() keys epoch-0 reads
domain-wide (no task in the key -- still shared across tasks, pristine DB
only) and epoch>0 reads task-private (task joins the key -- never shared
across tasks, or with a task's own reward-phase replay, once either has
written); and Env.calculate_reward is wrapped so every tool call made
*during* it (MEMO.in_reward_phase) bypasses the memo entirely -- no key, no
epoch bump, no serve, no commit -- since it runs against a separately
reloaded DB, not the live task's own state, and committing its writes/reads
into the memo would equally mis-key them against whichever task or phase
comes next.

The T0 response-cache proxy (oit/response_proxy.py) keys a response as
sha256{model, messages, temperature, top_p, max_tokens, stop} with no
notion of session -- so a hit can cross task/session boundaries, which
breaks the paper's IV-D rule (an LLM-response hit must stay within its
serving session; the key deliberately omits the seed to catch search
repeats, so without a session boundary independent sessions would share
one random sample). In tau-bench specifically every T0 hit crossed tasks:
the user-simulator's own warm-up request (LLMUserSimulationEnv.__init__ ->
reset() -> generate_next_message(), tau_bench/envs/user.py:46-52,81-89) is
identical across every task, so it hit on every task after the first.
Fixed by assigning a fresh session id per task (_session_scoped_get_env
below, wrapping tau_bench.run.get_env -- *before* Env.__init__ constructs
the user simulator and its warm-up fires) and injecting it as a request
header (T0_SESSION_HEADER) on every completion() call this process makes
(_wrap_completion, already the single choke point for both the agent's and
the user simulator's calls); the proxy's own copy only joins the key when
that header is present, so every other caller's behavior (and every call
this process makes before the first session is assigned) is unchanged.
"""
import copy
import csv
import hashlib
import json
import os
import time
import uuid

import litellm  # noqa: F401
import tau_bench.agents.chat_react_agent as cra
import tau_bench.envs.user as tuser
import tau_bench.run as tau_run
from tau_bench.agents.chat_react_agent import ChatReActAgent
from tau_bench.envs.base import Env
from tau_bench.run import run
from tau_bench.types import RESPOND_ACTION_NAME, RunConfig

# Which tau-bench tools write state, for both this probe and the offline
# tool-reuse replay (experiments/02_reuse_e2e's tau checks import this
# constant from here rather than redefining it, to keep one source of truth
# -- src/ must not import from experiments/).
TAU_WRITE_TOOLS = {
    "return_delivered_order_items", "modify_pending_order_items", "cancel_pending_order",
    "update_reservation_flights", "transfer_to_human_agents", "modify_pending_order_address",
    "cancel_reservation", "book_reservation", "modify_user_address",
    "update_reservation_baggages", "send_certificate", "update_reservation_passengers",
    "modify_pending_order_payment", "exchange_delivered_order_items",
}

ACC = {
    "agent_llm_ms": 0.0, "llm_calls": 0,
    "tool_ms": 0.0, "tool_calls": 0,
    "usersim_ms": 0.0, "usersim_calls": 0,
}

# Scope the T0 response-cache proxy (oit/response_proxy.py) to the current
# session -- the paper's IV-D rule is that an LLM-response hit must stay
# within its serving session (the response key deliberately omits the seed
# to catch search repeats, so without a session boundary independent
# sessions would share one random sample). CURRENT_SESSION is read by
# _wrap_completion below and set by _session_scoped_get_env.
T0_SESSION_HEADER = "X-TwinHash-Session"
CURRENT_SESSION = {"id": None}


def _wrap_completion(orig):
    def patched(*a, **k):
        eb = dict(k.get("extra_body") or {})
        ctk = dict(eb.get("chat_template_kwargs") or {})
        ctk.setdefault("enable_thinking", False)
        eb["chat_template_kwargs"] = ctk
        k["extra_body"] = eb
        if CURRENT_SESSION["id"] is not None:
            headers = dict(k.get("extra_headers") or {})
            headers.setdefault(T0_SESSION_HEADER, CURRENT_SESSION["id"])
            k["extra_headers"] = headers
        return orig(*a, **k)
    return patched


cra.completion = _wrap_completion(cra.completion)
tuser.completion = _wrap_completion(tuser.completion)

_orig_get_env = tau_run.get_env


def _session_scoped_get_env(*args, **kwargs):
    """Assign a fresh per-task session id BEFORE constructing the env --
    Env.__init__ (tau_bench/envs/base.py) calls load_user(...), whose
    LLMUserSimulationEnv.__init__ sends a warm-up completion request
    synchronously (tau_bench/envs/user.py:46-52,81-89, via self.reset() ->
    generate_next_message() -> completion()) -- so the session must already be
    set by the time this call returns. tau_bench.run._run(idx)'s own
    `isolated_env = get_env(..., task_index=idx)` (tau_bench/run.py:67-74)
    always passes task_index explicitly; the one call that doesn't
    (tau_bench.run.run()'s own setup call, just to read env.tools_info/
    env.wiki for agent construction -- that Env instance is discarded) gets a
    one-off "setup" session instead, isolating it from every real task."""
    task_index = kwargs.get("task_index", "setup")
    CURRENT_SESSION["id"] = f"task{task_index}-{uuid.uuid4().hex[:12]}"
    return _orig_get_env(*args, **kwargs)


tau_run.get_env = _session_scoped_get_env

_orig_gen = ChatReActAgent.generate_next_step


def _timed_gen(self, messages):
    t0 = time.perf_counter_ns()
    try:
        return _orig_gen(self, messages)
    finally:
        ACC["agent_llm_ms"] += (time.perf_counter_ns() - t0) / 1e6
        ACC["llm_calls"] += 1


ChatReActAgent.generate_next_step = _timed_gen


def _digest128(text: str) -> str:
    return hashlib.blake2b(" ".join(str(text).split()).encode("utf-8", errors="replace"),
                           digest_size=16).hexdigest()


class ToolMemo:
    def __init__(self, mode: str, env_name: str, events_path: str):
        assert mode in ("observe", "memoize")
        self.mode = mode
        self.env_name = env_name
        self.epoch = 0
        self.task_id = None  # current task, set by begin_task()
        self.in_reward_phase = False  # see Env.calculate_reward patch below
        self.fp: dict = {}        # key -> first output fp
        self.resp: dict = {}      # key -> deepcopy of EnvResponse (memoize)
        self.counters = {"tool_reads": 0, "tool_writes": 0, "repeat_reads": 0,
                         "verified": 0, "mismatch": 0, "reused": 0}
        self._ev = open(events_path, "a", encoding="utf-8")

    def begin_task(self, task_id) -> None:
        """Reset per-task state at a fresh task boundary -- every task
        starts from its own pristine DB (tau_bench.run()'s isolated_env =
        get_env(..., task_index=idx), then ChatReActAgent.solve's
        env.reset(task_index=...)), so one epoch value otherwise names
        different DB states across tasks. Epoch-0 (pristine) entries stay
        shared across tasks by construction of key() below -- this only
        ends the task-private half of the previous task's key space;
        self.fp/self.resp are never cleared, since a task-private key
        (which embeds self.task_id) can never collide with a different
        task's, and an epoch-0 key is deliberately meant to keep being
        reused by whichever task reads it next."""
        self.task_id = task_id
        self.epoch = 0

    def key(self, tool: str, kwargs: dict) -> str:
        if self.epoch == 0:
            # Pristine task DB: domain-wide, no task in the key, so the
            # first task to read (tool, kwargs) before any write lets every
            # other task's equally-pristine read of it hit too (the paper's
            # rule: cross-task sharing only for epoch-0 objects).
            payload = {"env": self.env_name, "tool": tool, "args": kwargs, "epoch": 0}
        else:
            # Task has written at least once (live, via this same method) --
            # its DB has diverged from every other task's (and from its own
            # pristine state), so the key must never be reused by anything
            # else: task joins the key.
            payload = {"env": self.env_name, "task": self.task_id, "tool": tool,
                      "args": kwargs, "epoch": self.epoch}
        canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.blake2b(canon.encode("utf-8"), digest_size=16).hexdigest()

    def event(self, **kw):
        kw.setdefault("ts", time.time())
        kw.setdefault("mode", self.mode)
        kw.setdefault("epoch", self.epoch)
        kw.setdefault("task", self.task_id)  # self-describing task boundary
        self._ev.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")
        self._ev.flush()


MEMO: ToolMemo = None  # initialized in main()
_orig_step = Env.step
_orig_reset = Env.reset
_orig_calculate_reward = Env.calculate_reward


def _probe_reset(self, task_index=None):
    """The task-boundary hook -- ChatReActAgent.solve calls
    env.reset(task_index=...) once, right before its action loop, for every
    task (tau_bench/agents/chat_react_agent.py:73). self.task_index is only
    authoritative once the original reset() has set it (it defaults to a
    random index when task_index is None), so begin_task() runs after."""
    resp = _orig_reset(self, task_index)
    MEMO.begin_task(self.task_index)
    return resp


Env.reset = _probe_reset


def _probe_calculate_reward(self):
    """Env.calculate_reward (tau_bench/envs/base.py:124-136) reloads the
    pristine DB into self.data and replays the task's own gold actions
    through self.step(...), which resolves to the patched _probe_step
    below -- MEMO.in_reward_phase tells it to bypass the memo entirely for
    the duration (no key, no epoch bump, no serve, no commit), since this
    runs against reloaded data, not the live task's own DB state. No gold
    action can itself set done=True (calculate_reward already skips every
    self.terminate_tools action, and gold actions are never
    RESPOND_ACTION_NAME), so this can never re-enter itself; a plain bool
    is enough."""
    MEMO.in_reward_phase = True
    try:
        return _orig_calculate_reward(self)
    finally:
        MEMO.in_reward_phase = False


Env.calculate_reward = _probe_calculate_reward


def _probe_step(self, action):
    name = getattr(action, "name", None)
    if name == RESPOND_ACTION_NAME:
        t0 = time.perf_counter_ns()
        try:
            return _orig_step(self, action)
        finally:
            ACC["usersim_ms"] += (time.perf_counter_ns() - t0) / 1e6
            ACC["usersim_calls"] += 1

    is_write = name in TAU_WRITE_TOOLS

    if MEMO.in_reward_phase:
        # Reward-phase replay -- never touch the memo (see
        # Env.calculate_reward patch above). Still timed/counted exactly
        # like a normal call, just entirely outside ToolMemo's key/epoch/
        # fp/resp state, tagged phase="gold" for offline analysis.
        t0 = time.perf_counter_ns()
        try:
            resp = _orig_step(self, action)
        finally:
            dt = (time.perf_counter_ns() - t0) / 1e6
            ACC["tool_ms"] += dt
            ACC["tool_calls"] += 1
        obs = getattr(resp, "observation", "")
        if is_write:
            MEMO.counters["tool_writes"] += 1
            MEMO.event(tool=name, is_write=True, elapsed_ms=round(dt, 3), phase="gold",
                       output_bytes=len(str(obs).encode("utf-8")), output_digest=_digest128(obs))
        else:
            MEMO.counters["tool_reads"] += 1
            MEMO.event(tool=name, is_write=False, elapsed_ms=round(dt, 3), phase="gold",
                       reused=False, hit=False, verified=False,
                       output_bytes=len(str(obs).encode("utf-8")), output_digest=_digest128(obs))
        return resp

    kwargs = dict(getattr(action, "kwargs", None) or {})

    if is_write:
        t0 = time.perf_counter_ns()
        try:
            resp = _orig_step(self, action)
        finally:
            dt = (time.perf_counter_ns() - t0) / 1e6
            ACC["tool_ms"] += dt
            ACC["tool_calls"] += 1
        MEMO.counters["tool_writes"] += 1
        obs = getattr(resp, "observation", "")
        MEMO.event(tool=name, is_write=True, elapsed_ms=round(dt, 3), phase="agent",
                   output_bytes=len(str(obs).encode("utf-8")), output_digest=_digest128(obs))
        MEMO.epoch += 1  # advance the epoch once the write completes (replay semantics)
        return resp

    # read-only tool
    k = MEMO.key(name, kwargs)
    if MEMO.mode == "memoize" and k in MEMO.resp:
        MEMO.counters["tool_reads"] += 1
        MEMO.counters["repeat_reads"] += 1
        MEMO.counters["reused"] += 1
        ACC["tool_calls"] += 1  # counted as a call, but only the ~0 serving time
        MEMO.event(tool=name, is_write=False, elapsed_ms=0.0, reused=True, phase="agent",
                   hit=True, verified=True, output_digest=MEMO.fp.get(k, ""),
                   output_bytes=len(str(getattr(MEMO.resp[k], "observation", "")).encode("utf-8")))
        return copy.deepcopy(MEMO.resp[k])

    t0 = time.perf_counter_ns()
    try:
        resp = _orig_step(self, action)
    finally:
        dt = (time.perf_counter_ns() - t0) / 1e6
        ACC["tool_ms"] += dt
        ACC["tool_calls"] += 1
    MEMO.counters["tool_reads"] += 1
    obs = getattr(resp, "observation", "")
    dig = _digest128(obs)
    repeat = k in MEMO.fp
    verified = repeat and MEMO.fp[k] == dig
    if repeat:
        MEMO.counters["repeat_reads"] += 1
        if verified:
            MEMO.counters["verified"] += 1
        else:
            MEMO.counters["mismatch"] += 1
    else:
        MEMO.fp[k] = dig
        if MEMO.mode == "memoize":
            MEMO.resp[k] = copy.deepcopy(resp)
    MEMO.event(tool=name, is_write=False, elapsed_ms=round(dt, 3), reused=False, phase="agent",
               hit=repeat, verified=verified, output_bytes=len(str(obs).encode("utf-8")),
               output_digest=dig)
    return resp


Env.step = _probe_step


def main() -> None:
    global MEMO
    env_name = os.environ["TAU_ENV"]
    task_ids = [int(x) for x in os.environ["TAU_TASK_IDS"].split()]
    mode = os.environ["TAU_PROBE_MODE"]
    out_csv = os.environ["TAU_RESULTS_CSV"]
    events_path = os.environ["TAU_EVENTS_JSONL"]
    model = os.environ.get("TAU_MODEL", "qwen3-14b")
    log_dir = os.environ.get("TAU_LOG_DIR", "/tmp/tau_probe")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    MEMO = ToolMemo(mode, env_name, events_path)

    cfg = RunConfig(
        model_provider="openai", user_model_provider="openai",
        model=model, user_model=model,
        num_trials=1, env=env_name, agent_strategy="act",
        temperature=0.0, task_split="test",
        start_index=0, end_index=-1, task_ids=task_ids,
        log_dir=log_dir, max_concurrency=1, seed=10, shuffle=0,
        user_strategy="llm", few_shot_displays_path=None,
    )
    t0 = time.time()
    results = run(cfg)
    wall_s = time.time() - t0

    row = {
        "domain": env_name, "mode": mode, "tasks": len(task_ids),
        "wall_s": round(wall_s, 1),
        "tool_calls": ACC["tool_calls"], "llm_calls": ACC["llm_calls"],
        "tool_ms_sum": round(ACC["tool_ms"], 1),
        "agent_llm_ms_sum": round(ACC["agent_llm_ms"], 1),
        "usersim_ms_sum": round(ACC["usersim_ms"], 1),
        "usersim_calls": ACC["usersim_calls"],
        **MEMO.counters,
        "n_results": len(results),
        "rewards_sum": round(sum(float(getattr(r, "reward", 0.0) or 0.0) for r in results), 2),
        "thinking": "off", "max_tokens": os.environ.get("TAU_BENCH_MAX_TOKENS", ""),
    }
    newfile = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if newfile:
            w.writeheader()
        w.writerow(row)
    print("[tau-probe]", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
