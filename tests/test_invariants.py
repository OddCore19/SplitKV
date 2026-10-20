"""生命周期不变量 + 故障注入测试（Week 2 / 2.5）。

覆盖 PRD 的关键不变量：无泄漏、无负容量、故障清理、重复事件幂等、终态收束。
"""

from __future__ import annotations

import random

from splitkv.core.domain import HealthStatus, LifecycleState, Request, WorkerRole
from splitkv.core.performance import AnalyticPerformanceModel
from splitkv.policies.joint import JointPD
from splitkv.sim.event_loop import EventKind, Simulator, generate_workload


def _sim(env, seed=1):
    return Simulator(JointPD(AnalyticPerformanceModel(), env), env, seed=seed)


def _assert_end_invariants(sim, env):
    """模拟结束后必须成立：全员终态、无泄漏、容量在界内。"""
    assert all(st.state is LifecycleState.TERMINAL for st in sim.requests.values())
    assert sim.reservations == {}
    for w in env.workers:
        if w.role is WorkerRole.DECODE:
            free = sim.worker_state[w.worker_id].free_kv_blocks
            assert free is not None
            assert 0 <= free <= (w.max_kv_blocks or 0)


def test_capacity_bounds_throughout_and_no_leak(env):
    sim = _sim(env, seed=5)
    arrivals = generate_workload(random.Random(5), 40, 8.0, 1500, 200)
    for a in arrivals:
        sim.queue.push(a.time, EventKind.REQUEST_ARRIVAL, a.request.request_id, a.request)

    for _ in range(50):
        sim.run(until=sim.now + 0.5)
        for w in env.workers:
            if w.role is WorkerRole.DECODE:
                free = sim.worker_state[w.worker_id].free_kv_blocks
                assert free is not None and 0 <= free <= w.max_kv_blocks

    sim.run(until=1e6)
    _assert_end_invariants(sim, env)


def test_worker_failure_cleans_up_affected_requests(env):
    sim = _sim(env)
    for i in range(4):
        sim.queue.push(float(i), EventKind.REQUEST_ARRIVAL, f"r{i}", Request(f"r{i}", 4000, (), 40))
    sim.run(until=0.5)  # r0 已进入 prefill，并选中某个 decode worker

    active = [st for st in sim.requests.values() if st.state is not LifecycleState.TERMINAL]
    assert active
    target = active[0].decode_worker_id
    sim.inject_worker_failure(target)
    sim.run(until=1e6)

    assert sim.worker_state[target].health is HealthStatus.UNHEALTHY
    assert "worker_failed" in [c.outcome for c in sim.metrics.completions]
    _assert_end_invariants(sim, env)


def test_duplicate_completion_event_is_ignored(env):
    sim = _sim(env)
    sim.queue.push(0.0, EventKind.REQUEST_ARRIVAL, "r", Request("r", 1000, (), 20))
    sim.run(until=1e6)
    recorded = len(sim.metrics.completions)
    assert recorded == 1

    # 迟到的重复完成事件（请求已终态）应被忽略
    sim.queue.push(sim.now + 1.0, EventKind.DECODE_COMPLETE, "r", generation=0)
    sim.run(until=1e6)
    assert len(sim.metrics.completions) == recorded


def test_decode_start_only_after_transfer(env):
    sim = _sim(env)
    for i in range(5):
        sim.queue.push(float(i), EventKind.REQUEST_ARRIVAL, f"r{i}", Request(f"r{i}", 2000, (), 40))
    sim.run(until=1e6)

    for st in sim.requests.values():
        if st.decode_start is not None:
            assert st.prefill_end is not None
            assert st.decode_start >= st.prefill_end
