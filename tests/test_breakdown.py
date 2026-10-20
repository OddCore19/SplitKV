"""决策解释测试（Week 2 / 2.6）。

验证 accept / reject 都带有：可行候选数、被拒原因、人类可读理由，
以及 accept 的分项成本。
"""

from __future__ import annotations

from splitkv.core.domain import (
    ClusterSnapshot,
    ExecutionPlan,
    HealthStatus,
    Rejection,
    RejectionReason,
    WorkerReport,
    WorkerRole,
)
from splitkv.core.performance import AnalyticPerformanceModel
from splitkv.policies.joint import JointPD


def _snapshot(env, *, p_queued=None, d_free=None, health=None, links=None):
    p_queued = p_queued or {}
    d_free = d_free or {}
    health = health or {}
    reports = []
    for w in env.workers:
        h = health.get(w.worker_id, HealthStatus.HEALTHY)
        if w.role is WorkerRole.PREFILL:
            reports.append(
                WorkerReport(
                    worker_id=w.worker_id,
                    health=h,
                    queued_prompt_tokens=p_queued.get(w.worker_id, 0),
                )
            )
        else:
            reports.append(
                WorkerReport(
                    worker_id=w.worker_id,
                    health=h,
                    free_kv_blocks=d_free.get(w.worker_id, 100000),
                    active_requests=0,
                )
            )
    return ClusterSnapshot(
        workers=env.workers,
        reports=tuple(reports),
        cache=(),
        links=tuple(links if links is not None else env.links),
        observed_at=1.0,
    )


def test_accept_breakdown_is_complete(env, sample_request):
    plan = JointPD(AnalyticPerformanceModel(), env).schedule(
        sample_request, _snapshot(env)
    )
    assert isinstance(plan, ExecutionPlan)
    b = plan.breakdown
    assert b.feasible_candidates >= 1
    assert b.reason

    c = plan.phase_costs
    for value in (
        c.prefill_queue_s,
        c.cache_readiness_s,
        c.prefill_compute_s,
        c.kv_transfer_s,
        c.decode_queue_s,
        c.decode_service_risk_s,
    ):
        assert value >= 0
        assert value != float("inf")


def test_reject_breakdown_over_capacity(env, sample_request):
    result = JointPD(AnalyticPerformanceModel(), env).schedule(
        sample_request, _snapshot(env, d_free={"d0": 0, "d1": 0})
    )
    assert isinstance(result, Rejection)
    assert result.breakdown.feasible_candidates == 0
    assert RejectionReason.OVER_CAPACITY in result.breakdown.rejected_reasons
    assert result.breakdown.reason


def test_reject_breakdown_no_link(env, sample_request):
    result = JointPD(AnalyticPerformanceModel(), env).schedule(
        sample_request, _snapshot(env, links=[])
    )
    assert isinstance(result, Rejection)
    assert RejectionReason.NO_LINK in result.breakdown.rejected_reasons


def test_reject_breakdown_unhealthy_workers(env, sample_request):
    result = JointPD(AnalyticPerformanceModel(), env).schedule(
        sample_request,
        _snapshot(
            env,
            health={
                "p0": HealthStatus.UNHEALTHY,
                "p1": HealthStatus.UNHEALTHY,
            },
        ),
    )
    assert isinstance(result, Rejection)
    assert RejectionReason.UNHEALTHY_WORKER in result.breakdown.rejected_reasons
