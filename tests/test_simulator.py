"""模拟器测试（1.6c）。

覆盖最小生命周期、确定性与指标字段。

TODO(Week 2)：故障注入、取消、租约回收、无 reservation leak 等不变量测试。
"""

from __future__ import annotations

import random

from splitkv.core.domain import LifecycleState
from splitkv.policies.baselines import LeastQueue
from splitkv.sim.event_loop import EventKind, Simulator, generate_workload


def _run(env, seed=1, n=5):
    """用给定 seed 生成 workload 并跑完模拟，返回 Simulator。"""
    sim = Simulator(LeastQueue(), env, seed=seed)
    arrivals = generate_workload(random.Random(seed), n, 2.0, 200, 30)
    for a in arrivals:
        sim.queue.push(a.time, EventKind.REQUEST_ARRIVAL, a.request.request_id, a.request)
    sim.run(until=1e6)
    return sim


def test_full_lifecycle_reaches_terminal(env):
    sim = _run(env, seed=1, n=4)
    assert len(sim.metrics.completions) == 4
    assert all(r.outcome == "completed" for r in sim.metrics.completions)
    assert all(state.state is LifecycleState.TERMINAL for state in sim.requests.values())


def test_determinism_same_seed(env):
    a = _run(env, seed=7, n=8)
    b = _run(env, seed=7, n=8)
    # CompletionRecord 是 dataclass，可直接按值比较
    assert a.metrics.completions == b.metrics.completions


def test_different_seed_changes_workload(env):
    a = _run(env, seed=1, n=8)
    b = _run(env, seed=2, n=8)
    assert a.metrics.completions != b.metrics.completions


def test_metrics_have_required_fields(env):
    sim = _run(env, seed=3, n=5)
    for r in sim.metrics.completions:
        assert r.ttft_s is not None
        assert r.tpot_s is not None
        assert r.prefill_worker_id is not None
        assert r.decode_worker_id is not None
