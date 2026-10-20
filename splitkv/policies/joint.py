"""联合 P/D 选择策略（Week 2 / 2.1）。

与 baselines 的"独立选 P、再独立选 D"不同，本策略**枚举所有可行 (P, D) 组合**，
用 :class:`~splitkv.core.performance.PerformanceModel` 估计每一对的分阶段成本
``PhaseCostEstimate``，选总成本最低者。这是 SplitKV 相对基线的第一个 novelty
（PRD ablation: "joint P/D cost"）。

Week 2 边界：

- 先用最简目标 ``score = total_s + w × decode_service_risk_s``；SLO 归一化、
  transferred-bytes 惩罚留到 2.6 / Week 4。
- 缓存复用固定为 ``RECOMPUTE``（Week 3 再做 fetch-vs-recompute）。
- 不做 reservation（2.2 加）、不做拓扑路由优化（Week 3）。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.cache import cache_readiness_seconds, reusable_tokens
from ..core.domain import (
    CacheTier,
    ClusterSnapshot,
    DecisionBreakdown,
    ExecutionPlan,
    HealthStatus,
    PhaseCostEstimate,
    Rejection,
    RejectionReason,
    Request,
    ReuseAction,
    Worker,
    WorkerRole,
)
from ..core.environment import Environment
from ..core.interface import SchedulingDecision, SchedulingPolicy
from ..core.performance import PerformanceModel
from .common import find_link, report_index, workers_of_role


@dataclass(frozen=True)
class JointConfig:
    """联合打分配置（PRD: weights are configuration）。"""

    w_decode_risk: float = 1.0  # decode 服务风险项权重


class JointPD(SchedulingPolicy):
    """枚举 (P, D) 组合并最小化预测成本的联合调度策略。

    Args:
        perf_model: 性能模型（估成本）。
        env: 部署环境（提供设备速率）。
        config: 打分权重。
    """

    def __init__(
        self,
        perf_model: PerformanceModel,
        env: Environment,
        config: JointConfig = JointConfig(),
    ) -> None:
        self.perf = perf_model
        self.env = env
        self.config = config

    def schedule(self, request: Request, snapshot: ClusterSnapshot) -> SchedulingDecision:
        p_workers, rejected = self._feasible_prefill(snapshot)
        d_workers, d_rejected = self._feasible_decode(request, snapshot)
        rejected |= d_rejected

        best: tuple[float, str, str, PhaseCostEstimate] | None = None
        feasible = 0

        for p in p_workers:
            for d in d_workers:
                link = find_link(snapshot, p.worker_id, d.worker_id)
                if link is None:
                    rejected.add(RejectionReason.NO_LINK)
                    continue  # 无链路 = 该 pair 不可行
                costs = self.perf.phase_costs(request, p, d, link, snapshot, self.env)
                score = (
                    costs.total_s
                    + self.config.w_decode_risk * costs.decode_service_risk_s
                )
                feasible += 1
                if best is None or score < best[0]:
                    best = (score, p.worker_id, d.worker_id, costs)

        reasons = tuple(sorted(rejected, key=lambda r: r.value))

        if best is None:
            return Rejection(
                reason=RejectionReason.NO_FEASIBLE_PAIR,
                detail="no feasible P/D pair (health / capacity / link)",
                breakdown=DecisionBreakdown(
                    feasible_candidates=0,
                    rejected_reasons=reasons,
                    reason="joint_pd: no feasible pair",
                ),
            )

        score, p_id, d_id, costs = best
        cache_obs = tuple(o for o in snapshot.cache if o.worker_id == p_id)
        reuse = reusable_tokens(request, cache_obs)
        readiness = cache_readiness_seconds(
            request,
            cache_obs,
            {
                CacheTier.L1_GPU: self.env.cache_config.l1_restore_s,
                CacheTier.L2_CPU: self.env.cache_config.l2_restore_s,
                CacheTier.L3_EXTERNAL: self.env.cache_config.l3_restore_s,
            },
        )
        if reuse == 0:
            action = ReuseAction.RECOMPUTE
        elif readiness > 0:
            action = ReuseAction.PREFETCH
        else:
            action = ReuseAction.REUSE

        return ExecutionPlan(
            prefill_worker_id=p_id,
            decode_worker_id=d_id,
            reuse_action=action,
            reusable_tokens=reuse,
            prefix_source_worker_id=p_id if reuse > 0 else None,
            phase_costs=costs,
            breakdown=DecisionBreakdown(
                feasible_candidates=feasible,
                rejected_reasons=reasons,
                reason=(
                    f"joint_pd: {p_id}/{d_id} "
                    f"score={score:.4f}s total={costs.total_s:.4f}s"
                ),
            ),
        )

    def _feasible_prefill(
        self, snapshot: ClusterSnapshot
    ) -> tuple[list[Worker], set[RejectionReason]]:
        """健康（非 UNHEALTHY）的 prefill worker，及被拒原因集合。"""
        reports = report_index(snapshot)
        result: list[Worker] = []
        rejected: set[RejectionReason] = set()
        for w in workers_of_role(snapshot, WorkerRole.PREFILL):
            rep = reports.get(w.worker_id)
            if rep is not None and rep.health is HealthStatus.UNHEALTHY:
                rejected.add(RejectionReason.UNHEALTHY_WORKER)
                continue
            result.append(w)
        return result, rejected

    def _feasible_decode(
        self, request: Request, snapshot: ClusterSnapshot
    ) -> tuple[list[Worker], set[RejectionReason]]:
        """健康且空闲 KV 足够的 decode worker（未知按不安全处理）。"""
        reports = report_index(snapshot)
        required = self.perf.required_blocks(request)
        result: list[Worker] = []
        rejected: set[RejectionReason] = set()
        for w in workers_of_role(snapshot, WorkerRole.DECODE):
            rep = reports.get(w.worker_id)
            if rep is not None and rep.health is HealthStatus.UNHEALTHY:
                rejected.add(RejectionReason.UNHEALTHY_WORKER)
                continue
            if rep is None or rep.free_kv_blocks is None or rep.free_kv_blocks < required:
                rejected.add(RejectionReason.OVER_CAPACITY)
                continue
            result.append(w)
        return result, rejected
