"""联合 P/D 策略测试（Week 2 / 2.1）。

覆盖联合选择的核心行为：链路权衡、无链路排除、容量过滤、拒绝、确定性。
"""

from __future__ import annotations

from splitkv.core.domain import (
    ClusterSnapshot,
    ExecutionPlan,
    Rejection,
    RejectionReason,
    Request,
    WorkerReport,
    WorkerRole,
)
from splitkv.core.performance import AnalyticPerformanceModel
from splitkv.policies.joint import JointPD


def _snapshot(env, *, p_queued=None, d_free=None, d_active=None, links=None):
    """构造快照；未指定的 worker 用默认负载/容量。"""
    p_queued = p_queued or {}
    d_free = d_free or {}
    d_active = d_active or {}
    reports = []
    for w in env.workers:
        if w.role is WorkerRole.PREFILL:
            reports.append(
                WorkerReport(
                    worker_id=w.worker_id,
                    queued_prompt_tokens=p_queued.get(w.worker_id, 0),
                )
            )
        else:
            reports.append(
                WorkerReport(
                    worker_id=w.worker_id,
                    free_kv_blocks=d_free.get(w.worker_id, 100000),
                    active_requests=d_active.get(w.worker_id, 0),
                )
            )
    return ClusterSnapshot(
        workers=env.workers,
        reports=tuple(reports),
        cache=(),
        links=tuple(links if links is not None else env.links),
        observed_at=1.0,
    )


def test_prefers_faster_link_pair(env):
    # p1 更闲；p1-d1 是 400Gbps 快链路，p1-d0 是 100Gbps 跨链路 → 应选 p1/d1
    snap = _snapshot(env, p_queued={"p0": 500, "p1": 0}, d_free={"d0": 10000, "d1": 8000})
    plan = JointPD(AnalyticPerformanceModel(), env).schedule(
        Request("r", 2000, (), 100), snap
    )
    assert isinstance(plan, ExecutionPlan)
    assert (plan.prefill_worker_id, plan.decode_worker_id) == ("p1", "d1")


def test_excludes_pairs_without_link(env):
    # 只保留 p0-d0 链路：其他 pair 应被排除，只能选 p0/d0
    only = [link for link in env.links if link.link_id == "p0-d0"]
    snap = _snapshot(env, p_queued={"p0": 500, "p1": 0}, links=only)
    plan = JointPD(AnalyticPerformanceModel(), env).schedule(
        Request("r", 100, (), 10), snap
    )
    assert isinstance(plan, ExecutionPlan)
    assert (plan.prefill_worker_id, plan.decode_worker_id) == ("p0", "d0")
    assert plan.breakdown.feasible_candidates == 1


def test_excludes_over_capacity_decode(env):
    # d0 KV 不足 → 只能选 d1
    snap = _snapshot(env, d_free={"d0": 1, "d1": 10000})
    plan = JointPD(AnalyticPerformanceModel(), env).schedule(
        Request("r", 2000, (), 100), snap
    )
    assert isinstance(plan, ExecutionPlan)
    assert plan.decode_worker_id == "d1"


def test_rejection_when_no_decode_capacity(env):
    snap = _snapshot(env, d_free={"d0": 0, "d1": 0})
    result = JointPD(AnalyticPerformanceModel(), env).schedule(
        Request("r", 2000, (), 100), snap
    )
    assert isinstance(result, Rejection)
    assert result.reason is RejectionReason.NO_FEASIBLE_PAIR


def test_deterministic(env):
    snap = _snapshot(env, p_queued={"p0": 100, "p1": 50})
    policy = JointPD(AnalyticPerformanceModel(), env)
    req = Request("r", 500, (), 50)
    assert policy.schedule(req, snap) == policy.schedule(req, snap)
