"""基线策略测试（1.6c）。

覆盖四个基线的选择行为、角色过滤、拒绝与决策解释。
"""

from __future__ import annotations

from splitkv.core.domain import (
    CacheObservation,
    CacheTier,
    ClusterSnapshot,
    ExecutionPlan,
    Rejection,
    RejectionReason,
    WorkerReport,
    WorkerRole,
)
from splitkv.policies.baselines import (
    CacheAware,
    LeastQueue,
    PowerOfTwo,
    RoundRobin,
)


def _snapshot(env, pw_loads=None, dw_free=None, cache=()):
    """构造可定制负载/缓存的快照。"""
    reports = []
    for w in env.workers:
        if w.role is WorkerRole.PREFILL:
            reports.append(
                WorkerReport(
                    worker_id=w.worker_id,
                    queued_prompt_tokens=(pw_loads or {}).get(w.worker_id, 0),
                )
            )
        else:
            reports.append(
                WorkerReport(
                    worker_id=w.worker_id,
                    free_kv_blocks=(dw_free or {}).get(w.worker_id, 0),
                )
            )
    return ClusterSnapshot(
        workers=env.workers,
        reports=tuple(reports),
        cache=cache,
        links=env.links,
        observed_at=1.0,
    )


def test_least_queue_picks_min_queued_prefill(env, sample_request):
    snap = _snapshot(env, pw_loads={"p0": 500, "p1": 10})
    plan = LeastQueue().schedule(sample_request, snap)
    assert isinstance(plan, ExecutionPlan)
    assert plan.prefill_worker_id == "p1"


def test_least_queue_picks_max_free_kv_decode(env, sample_request):
    snap = _snapshot(env, dw_free={"d0": 10, "d1": 5000})
    plan = LeastQueue().schedule(sample_request, snap)
    assert isinstance(plan, ExecutionPlan)
    assert plan.decode_worker_id == "d1"


def test_cache_aware_filters_to_prefill_workers(env, sample_request):
    # decode worker 上 reusable 明显更高，但不应被选作 prefill
    cache = (
        CacheObservation(worker_id="p0", prefix_id="blk1", reusable_tokens=50, tier=CacheTier.L1_GPU),
        CacheObservation(worker_id="d0", prefix_id="blk1", reusable_tokens=9999, tier=CacheTier.L1_GPU),
    )
    plan = CacheAware().schedule(sample_request, _snapshot(env, cache=cache))
    assert isinstance(plan, ExecutionPlan)
    assert plan.prefill_worker_id == "p0"


def test_round_robin_rotates(env, sample_request):
    snap = _snapshot(env)
    policy = RoundRobin()
    picks = [policy.schedule(sample_request, snap).prefill_worker_id for _ in range(4)]
    assert len(set(picks)) > 1


def test_power_of_two_is_deterministic(env, sample_request):
    snap = _snapshot(env, pw_loads={"p0": 1, "p1": 2}, dw_free={"d0": 1, "d1": 2})
    assert PowerOfTwo().schedule(sample_request, snap) == PowerOfTwo().schedule(sample_request, snap)


def test_empty_cluster_returns_rejection(sample_request):
    empty = ClusterSnapshot(workers=(), reports=(), cache=(), links=(), observed_at=0.0)
    for policy in (RoundRobin(), PowerOfTwo(), LeastQueue(), CacheAware()):
        result = policy.schedule(sample_request, empty)
        assert isinstance(result, Rejection)
        assert result.reason is RejectionReason.NO_FEASIBLE_PAIR


def test_plans_have_decision_reason(env, sample_request):
    snap = _snapshot(env)
    for policy in (RoundRobin(), PowerOfTwo(), LeastQueue(), CacheAware()):
        plan = policy.schedule(sample_request, snap)
        assert isinstance(plan, ExecutionPlan)
        assert plan.breakdown.reason
