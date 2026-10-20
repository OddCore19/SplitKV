"""三级缓存模型 + 精确前缀匹配测试（Week 3 / 3.1、3.2）。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from splitkv.core.cache import cache_readiness_seconds, reusable_tokens
from splitkv.core.domain import (
    CacheObservation,
    CacheReadiness,
    CacheTier,
    ExecutionPlan,
    Request,
    ReuseAction,
)
from splitkv.core.environment import CacheConfig
from splitkv.core.performance import AnalyticPerformanceModel
from splitkv.policies.joint import JointPD
from splitkv.sim.event_loop import EventKind, Simulator

_RESTORE = {
    CacheTier.L1_GPU: 0.0,
    CacheTier.L2_CPU: 1e-5,
    CacheTier.L3_EXTERNAL: 1e-3,
}


def _obs(prefix_id, token_length, tier=CacheTier.L1_GPU, readiness=CacheReadiness.RESIDENT):
    return CacheObservation(
        worker_id="p0",
        prefix_id=prefix_id,
        token_length=token_length,
        tier=tier,
        readiness=readiness,
    )


# ---- 3.2 纯匹配 ----

def test_exact_leading_match():
    req = Request("r", 48, ("a", "b", "c"), 10)
    assert reusable_tokens(req, (_obs("a", 16), _obs("b", 16))) == 32


def test_match_stops_at_first_miss():
    req = Request("r", 48, ("a", "b", "c"), 10)
    assert reusable_tokens(req, (_obs("a", 16), _obs("c", 16))) == 16


def test_match_capped_at_prompt_length():
    req = Request("r", 20, ("a", "b"), 10)
    assert reusable_tokens(req, (_obs("a", 16), _obs("b", 16))) == 20


def test_evicting_entry_breaks_match():
    req = Request("r", 48, ("a", "b"), 10)
    obs = (_obs("a", 16, readiness=CacheReadiness.EVICTING), _obs("b", 16))
    assert reusable_tokens(req, obs) == 0


def test_readiness_depends_on_tier():
    req = Request("r", 48, ("a", "b"), 10)
    l2 = (_obs("a", 16, tier=CacheTier.L2_CPU), _obs("b", 16))
    assert cache_readiness_seconds(req, l2, _RESTORE) == pytest.approx(1e-5)
    l1 = (_obs("a", 16), _obs("b", 16))
    assert cache_readiness_seconds(req, l1, _RESTORE) == 0.0


# ---- 3.1 Simulator 缓存模型 ----

def test_prefix_admitted_after_prefill(env):
    model = AnalyticPerformanceModel()
    sim = Simulator(JointPD(model, env), env, seed=1)
    sim.queue.push(0.0, EventKind.REQUEST_ARRIVAL, "a", Request("a", 32, ("h0", "h1"), 10))
    sim.run(until=1e6)

    keys = set(sim.cache_entries)
    assert ("p0", "h0") in keys or ("p1", "h0") in keys


def test_second_request_reuses_admitted_prefix(env):
    model = AnalyticPerformanceModel()
    sim = Simulator(JointPD(model, env), env, seed=1)
    prefix = ("h0", "h1")
    sim.queue.push(0.0, EventKind.REQUEST_ARRIVAL, "a", Request("a", 32, prefix, 10))
    sim.run(until=1e6)
    assert sim.cache_entries

    plan = JointPD(model, env).schedule(Request("b", 32, prefix, 10), sim.snapshot())
    assert isinstance(plan, ExecutionPlan)
    assert plan.reusable_tokens == 32
    assert plan.reuse_action is ReuseAction.REUSE
    assert plan.phase_costs.prefill_compute_s == 0.0


def test_l1_overflow_demotes_to_l2(env):
    small = replace(
        env,
        cache_config=CacheConfig(
            l1_capacity_blocks=1,
            l2_capacity_blocks=100,
            l3_capacity_blocks=100,
        ),
    )
    model = AnalyticPerformanceModel()
    sim = Simulator(JointPD(model, small), small, seed=1)
    sim.queue.push(0.0, EventKind.REQUEST_ARRIVAL, "a", Request("a", 32, ("x0", "x1"), 10))
    sim.run(until=1e6)

    tiers = {obs.tier for obs in sim.cache_entries.values()}
    assert CacheTier.L2_CPU in tiers
