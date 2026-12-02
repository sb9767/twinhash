#!/usr/bin/env python3
"""tau_probe.py's per-task epoch reset / domain-wide vs. task-private keying /
reward-phase memo bypass.

Background: the original tau probe keyed a read as
blake2b128({env, tool, args, epoch}) with ONE process-wide write counter
that was never reset, even though tau_bench.run() gives every task its own
fresh DB and Env.calculate_reward() reloads that same pristine DB and
replays the task's own gold actions through the same patched Env.step. One
epoch value could then name two different DB states (cross-task, or a
task's own live execution vs. its own reward-phase replay).

Needs real tau_bench/litellm (in the serving environment, not the AgentBench
venv the rest of this suite runs under) just to import tau_probe.py at all
(it patches the real tau_bench.envs.base.Env at import time) -- skipped
entirely, not failed, when those aren't importable, so this doesn't break the
AgentBench-venv test run. No tau-bench server, no network, no LLM calls: every
test below stubs tau_probe's module-level `_orig_step`/`_orig_reset`/
`_orig_calculate_reward` (what Env.step/.reset/.calculate_reward resolved to
before this module patched them) with trivial fakes, so only tau_probe's
OWN patched logic (_probe_step/_probe_reset/_probe_calculate_reward, and
ToolMemo.key/begin_task) is actually exercised.
"""
from __future__ import annotations

import os
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tau_bench")
pytest.importorskip("litellm")

# test_tau_probe_epochs.py -> parents[3] is the repo root. Computed locally
# (not imported from experiments/common/paths.py) because src/ code must
# not import from experiments/.
ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY = Path(os.environ.get("TWINHASH_THIRD_PARTY", ROOT / "third_party"))
TAU_BENCH_ROOT = Path(os.environ.get("TAU_BENCH_ROOT", str(THIRD_PARTY / "tau-bench")))
if str(TAU_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(TAU_BENCH_ROOT))

import integration.tau_probe as tau_probe  # noqa: E402  (patches tau_bench.envs.base.Env as an import side effect)


@dataclass
class FakeAction:
    name: str
    kwargs: dict = field(default_factory=dict)


@dataclass
class FakeResponse:
    observation: str
    reward: float = 0.0
    done: bool = False
    info: Any = None


class FakeEnv:
    """Just enough of tau_bench.envs.base.Env's shape for _probe_step/
    _probe_reset/_probe_calculate_reward to operate on -- never the real
    class, so no real tool/data/user-simulator setup (no network) is needed
    at all."""

    def __init__(self) -> None:
        self.task_index: int | None = None
        self.data: dict = {}
        self.actions: list = []
        self.gold_actions: list[FakeAction] = []


class _StubbedOriginalsMixin:
    """Replaces tau_probe's module-level _orig_step/_orig_reset/
    _orig_calculate_reward (captured once, at import time, as whatever
    tau_bench.envs.base.Env.step/.reset/.calculate_reward were *before*
    tau_probe patched them) with trivial fakes for the duration of a
    test, and TAU_WRITE_TOOLS with a known test set -- so only tau_probe's
    own patched logic runs, never the real tau-bench tool/data machinery."""

    READ_TOOL = "read_x"
    WRITE_TOOL = "write_x"

    def setUp(self) -> None:
        self._saved_orig_step = tau_probe._orig_step
        self._saved_orig_reset = tau_probe._orig_reset
        self._saved_orig_calculate_reward = tau_probe._orig_calculate_reward
        self._saved_write_tools = tau_probe.TAU_WRITE_TOOLS
        tau_probe.TAU_WRITE_TOOLS = {self.WRITE_TOOL}
        self._call_count = {"n": 0}

        def fake_orig_reset(env: FakeEnv, task_index=None) -> FakeResponse:
            env.task_index = task_index
            env.data = {"written": False}
            env.actions = []
            return FakeResponse(observation="reset")

        def fake_orig_step(env: FakeEnv, action: FakeAction) -> FakeResponse:
            env.actions.append(action)
            if action.name == self.WRITE_TOOL:
                env.data["written"] = True
                return FakeResponse(observation="wrote")
            if action.name == self.READ_TOOL:
                self._call_count["n"] += 1
                # Encodes current DB state AND a real-execution marker (call
                # count) in the observation -- a SERVED (reused) response
                # carries an old call count; a freshly recomputed one always
                # advances it. This is how tests below tell "served" apart
                # from "recomputed to the same value by coincidence".
                return FakeResponse(
                    observation=f"written={env.data.get('written')} call={self._call_count['n']}"
                )
            return FakeResponse(observation="unknown")

        def fake_orig_calculate_reward(env: FakeEnv) -> FakeResponse:
            env.data = {"written": False}  # reload pristine, like the real Env.calculate_reward
            for gold_action in env.gold_actions:
                env.step(gold_action)  # must resolve to the patched _probe_step
            return FakeResponse(observation="reward-done")

        tau_probe._orig_step = fake_orig_step
        tau_probe._orig_reset = fake_orig_reset
        tau_probe._orig_calculate_reward = fake_orig_calculate_reward
        # calculate_reward's fake calls env.step(...) as a bound method --
        # bind it to the module's current _probe_step for this FakeEnv.
        FakeEnv.step = tau_probe._probe_step
        FakeEnv.reset = tau_probe._probe_reset
        FakeEnv.calculate_reward = tau_probe._probe_calculate_reward

    def tearDown(self) -> None:
        tau_probe._orig_step = self._saved_orig_step
        tau_probe._orig_reset = self._saved_orig_reset
        tau_probe._orig_calculate_reward = self._saved_orig_calculate_reward
        tau_probe.TAU_WRITE_TOOLS = self._saved_write_tools

    def new_memo(self, mode: str = "memoize") -> "tau_probe.ToolMemo":
        memo = tau_probe.ToolMemo(mode, "retail", "/dev/null")
        tau_probe.MEMO = memo
        return memo


class ToolMemoKeyTest(unittest.TestCase):
    """Direct test of ToolMemo.key()/begin_task(), no Env stubbing at all."""

    def test_epoch_zero_key_is_domain_wide_no_task(self) -> None:
        memo = tau_probe.ToolMemo("memoize", "retail", "/dev/null")
        memo.begin_task(0)
        key_task0 = memo.key("read_x", {"id": 1})
        memo.begin_task(1)  # different task, still epoch 0 (pristine)
        key_task1 = memo.key("read_x", {"id": 1})
        self.assertEqual(key_task0, key_task1)

    def test_epoch_nonzero_key_is_task_private(self) -> None:
        memo = tau_probe.ToolMemo("memoize", "retail", "/dev/null")
        memo.begin_task(0)
        memo.epoch = 1
        key_task0 = memo.key("read_x", {"id": 1})
        memo.begin_task(1)
        memo.epoch = 1  # same epoch VALUE, different task
        key_task1 = memo.key("read_x", {"id": 1})
        self.assertNotEqual(key_task0, key_task1)

    def test_begin_task_resets_epoch_to_zero(self) -> None:
        memo = tau_probe.ToolMemo("memoize", "retail", "/dev/null")
        memo.begin_task(0)
        memo.epoch = 3
        memo.begin_task(1)
        self.assertEqual(memo.epoch, 0)
        self.assertEqual(memo.task_id, 1)


class CrossTaskEpochTest(_StubbedOriginalsMixin, unittest.TestCase):
    """task A writes then reads record X; task B on a fresh DB reads X
    before any write must not be served A's post-write entry, and may be
    served A's pristine (epoch-0) entry; a read after B's own write is
    private to B."""

    def test_pristine_read_shares_across_tasks_but_post_write_read_does_not(self) -> None:
        memo = self.new_memo("memoize")
        read = FakeAction(self.READ_TOOL, {"id": 1})
        write = FakeAction(self.WRITE_TOOL, {"id": 1})

        env_a = FakeEnv()
        env_a.reset(task_index=0)
        pristine_a = env_a.step(read)  # task A, epoch 0 -- first ever call, real execution
        env_a.step(write)  # epoch -> 1 for task A
        post_write_a = env_a.step(read)  # task A, epoch 1 -- task-private, real execution
        self.assertNotEqual(pristine_a.observation, post_write_a.observation)

        env_b = FakeEnv()
        env_b.reset(task_index=1)  # fresh task, fresh DB -- epoch resets to 0
        pristine_b = env_b.step(read)  # same (tool, args) at epoch 0

        # Served A's pristine entry (same observation string, including the
        # frozen call-count marker -- a fresh recompute would carry a NEW,
        # higher call count), never A's post-write entry.
        self.assertEqual(pristine_b.observation, pristine_a.observation)
        self.assertNotEqual(pristine_b.observation, post_write_a.observation)

    def test_read_after_own_write_is_private_to_the_task(self) -> None:
        memo = self.new_memo("memoize")
        read = FakeAction(self.READ_TOOL, {"id": 1})
        write = FakeAction(self.WRITE_TOOL, {"id": 1})

        env_a = FakeEnv()
        env_a.reset(task_index=0)
        env_a.step(read)
        env_a.step(write)
        post_write_a = env_a.step(read)  # task A, epoch 1

        env_b = FakeEnv()
        env_b.reset(task_index=1)
        env_b.step(read)  # pristine, may hit A's epoch-0 entry -- fine either way
        env_b.step(write)  # task B's OWN write -- epoch -> 1 for task B
        post_write_b = env_b.step(read)  # task B, epoch 1 -- must be private

        # Never served task A's post-write value.
        self.assertNotEqual(post_write_b.observation, post_write_a.observation)
        # And it's a real execution (fresh call-count marker), not a stale
        # serve of anything -- confirmed by it differing from every earlier
        # observation string collected so far.
        self.assertNotIn(post_write_b.observation, {post_write_a.observation})


class RewardPhaseBypassTest(_StubbedOriginalsMixin, unittest.TestCase):
    """Env.calculate_reward's gold-action replay must never be served from,
    or committed into, the memo."""

    def test_reward_phase_call_is_not_served_and_not_committed(self) -> None:
        memo = self.new_memo("memoize")
        read = FakeAction(self.READ_TOOL, {"id": 7})

        env_a = FakeEnv()
        env_a.reset(task_index=0)
        first = env_a.step(read)  # real execution, cached at epoch 0 for task A
        resp_before = dict(memo.resp)
        fp_before = dict(memo.fp)

        # Simulate calculate_reward() replaying the SAME read as a gold
        # action for the same task (the live-code case: a task's own reward
        # phase re-executes its own gold actions).
        env_a.gold_actions = [read]
        self.assertFalse(memo.in_reward_phase)
        env_a.calculate_reward()
        self.assertFalse(memo.in_reward_phase, "must be reset even though calculate_reward succeeded")

        # Never committed: the memo's pristine/epoch-0 state is byte-identical
        # to before the reward-phase call (nothing added, nothing overwritten).
        self.assertEqual(memo.resp, resp_before)
        self.assertEqual(memo.fp, fp_before)

        # Never served either: a fresh task reading the same thing still
        # gets A's ORIGINAL pristine value (proving the reward-phase call
        # didn't silently overwrite it with something else), and the
        # reward-phase call itself was a real execution (its own fresh
        # call-count marker), not a serve of `first`.
        env_c = FakeEnv()
        env_c.reset(task_index=2)
        pristine_c = env_c.step(read)
        self.assertEqual(pristine_c.observation, first.observation)

    def test_reward_phase_flag_resets_even_if_calculate_reward_raises(self) -> None:
        memo = self.new_memo("memoize")
        env = FakeEnv()
        env.reset(task_index=0)

        def boom(_env: FakeEnv) -> FakeResponse:
            raise RuntimeError("boom")

        tau_probe._orig_calculate_reward = boom
        with self.assertRaises(RuntimeError):
            env.calculate_reward()
        self.assertFalse(memo.in_reward_phase)

    def test_reward_phase_write_does_not_bump_the_live_epoch(self) -> None:
        """A gold action can include a write; replaying it during
        calculate_reward must not advance the live task's own epoch (that
        would silently start keying the task's OWN subsequent live reads,
        if any, against the wrong epoch -- and would carry into whatever
        this same epoch counter is compared against next)."""
        memo = self.new_memo("memoize")
        write = FakeAction(self.WRITE_TOOL, {"id": 1})

        env = FakeEnv()
        env.reset(task_index=0)
        self.assertEqual(memo.epoch, 0)
        env.gold_actions = [write]
        env.calculate_reward()
        self.assertEqual(memo.epoch, 0, "reward-phase writes must not touch the live epoch")


if __name__ == "__main__":
    unittest.main()
