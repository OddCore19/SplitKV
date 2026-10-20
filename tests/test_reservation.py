"""Reservation / 防 orphan 不变量测试（Week 2 / 2.2）。

核心不变量：**prefill 启动前必须已成功 reserve decode KV 容量**；
reservation 在请求终态时释放；容量永不为负。
"""

from __future__ import annotations

import random

from splitkv.core.domain import (
    ExecutionPlan,
    LifecycleState,
    ReuseAction,
    Request,
    WorkerRole,
)
from splitkv.core.performance import AnalyticPerformanceModel
from splitkv.policies.joint import JointPD
from splitkv.sim.event_loop import EventKind, Simulator, generate_workload


def _arrive(sim, request, t=0.0):
    sim.queue.push(t, EventKind.REQUEST_ARRIVAL, request.request_id, request)


def test_reservation_committed_before_prefill(env):
    model = AnalyticPerformanceModel()
    sim = Simulator(JointPD(model, env), env, seed=1)
    req = Request("r1", 2000, (), 100)
    _arrive(sim, req)
    sim.run(until=0.0)  # 只处理 arrival；prefill_complete 尚未触发

    assert "r1" in sim.reservations
    res = sim.reservations["r1"]
    assert res.decode_worker_id == sim.requests["r1"].decode_worker_id
    assert res.kv_blocks == model.required_blocks(req)
    # 容量已被扣减
    assert sim.worker_state[res.decode_worker_id].free_kv_blocks == 4096 - res.kv_blocks
    assert sim.requests["r1"].state is LifecycleState.PREFILLING


def test_reservation_released_after_completion(env):
    sim = Simulator(JointPD(AnalyticPerformanceModel(), env), env, seed=1)
    for i in range(5):
        _arrive(sim, Request(f"r{i}", 500, (), 50), t=float(i))
    sim.run(until=1e6)

    assert sim.reservations == {}
    for w in env.workers:
        if w.role is WorkerRole.DECODE:
            assert sim.worker_state[w.worker_id].free_kv_blocks == w.max_kv_blocks


def test_orphan_prevented_when_capacity_insufficient(env):
    class _OverCapacity:
        """无视容量，硬选 d0 —— 用于验证模拟器的 commit 门禁。"""

        def schedule(self, request, snapshot):
            return ExecutionPlan(
                prefill_worker_id="p0",
                decode_worker_id="d0",
                reuse_action=ReuseAction.RECOMPUTE,
            )

    sim = Simulator(_OverCapacity(), env, seed=1)
    big = Request("big", 200_000, (), 100)  # required blocks >> d0 的 4096
    _arrive(sim, big)
    sim.run(until=1e6)

    req_state = sim.requests["big"]
    assert req_state.state is LifecycleState.TERMINAL
    assert req_state.prefill_start is None  # prefill 从未启动
    assert sim.worker_state["d0"].free_kv_blocks == 4096  # 容量未被扣
    assert sim.reservations == {}
    assert sim.metrics.completions[0].outcome == "rejected"


def test_capacity_never_negative_under_load(env):
    sim = Simulator(JointPD(AnalyticPerformanceModel(), env), env, seed=3)
    arrivals = generate_workload(random.Random(3), 100, 5.0, 2000, 500)
    for a in arrivals:
        _arrive(sim, a.request, t=a.time)
    sim.run(until=1e6)

    for w in env.workers:
        if w.role is WorkerRole.DECODE:
            assert sim.worker_state[w.worker_id].free_kv_blocks >= 0
    # 无泄漏：所有非终态请求的 reservation 应已清空
    assert sim.reservations == {}
