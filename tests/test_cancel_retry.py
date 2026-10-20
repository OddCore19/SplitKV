"""取消 / 超时 / 重试 / 租约过期测试（Week 2 / 2.4）。"""

from __future__ import annotations

from splitkv.core.domain import LifecycleState, Request
from splitkv.core.performance import AnalyticPerformanceModel
from splitkv.policies.joint import JointPD
from splitkv.sim.event_loop import EventKind, Simulator


def _sim(env, **kwargs):
    return Simulator(JointPD(AnalyticPerformanceModel(), env), env, seed=1, **kwargs)


def _arrive(sim, request, t=0.0):
    sim.queue.push(t, EventKind.REQUEST_ARRIVAL, request.request_id, request)


def _outcomes(sim):
    return [c.outcome for c in sim.metrics.completions]


def test_cancel_from_prefilling_releases_capacity(env):
    sim = _sim(env)
    _arrive(sim, Request("r", 40000, (), 40))  # 长 prefill（10s）
    sim.run(until=0.0)
    assert sim.requests["r"].state is LifecycleState.PREFILLING
    dec = sim.requests["r"].decode_worker_id

    sim.queue.push(0.0, EventKind.CANCEL_REQUEST, "r", "cancelled")
    sim.run(until=1e6)

    assert sim.requests["r"].state is LifecycleState.TERMINAL
    assert sim.reservations == {}
    assert sim.worker_state[dec].free_kv_blocks == sim.workers[dec].max_kv_blocks
    assert "cancelled" in _outcomes(sim)


def test_timeout_terminates_request(env):
    sim = _sim(env, request_timeout=0.001)
    _arrive(sim, Request("r", 40000, (), 40))
    sim.run(until=1e6)

    assert sim.requests["r"].state is LifecycleState.TERMINAL
    assert "timeout" in _outcomes(sim)
    assert sim.reservations == {}


def test_stale_event_ignored_after_retry(env):
    sim = _sim(env)
    _arrive(sim, Request("r", 8000, (), 40))  # prefill 2s
    sim.run(until=0.0)
    # 此时 gen=0，队列里已有一个 PREFILL_COMPLETE(gen=0)
    sim._retry("r")  # gen -> 1，并重新入队 arrival(gen=1)
    assert sim.requests["r"].generation == 1

    sim.run(until=1e6)
    # 旧代际的 PREFILL_COMPLETE 被丢弃；请求只完成一次
    assert sim.requests["r"].state is LifecycleState.TERMINAL
    assert len(sim.metrics.completions) == 1


def test_lease_expiry_reclaims_reservation(env):
    sim = _sim(env, lease_ttl=0.001)  # 租约远短于 prefill
    _arrive(sim, Request("r", 40000, (), 40))
    sim.run(until=1e6)

    assert sim.requests["r"].state is LifecycleState.TERMINAL
    assert "lease_expired" in _outcomes(sim)
    assert sim.reservations == {}
    dec = sim.requests["r"].decode_worker_id
    assert sim.worker_state[dec].free_kv_blocks == sim.workers[dec].max_kv_blocks
