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

from ..core.domain import (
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
        p_workers = self._feasible_prefill(snapshot)
        d_workers = self._feasible_decode(request, snapshot)

        best: tuple[float, str, str, PhaseCostEstimate] | None = None
        feasible = 0

        for p in p_workers:
            for d in d_workers:
                link = find_link(snapshot, p.worker_id, d.worker_id)
                if link is None:
                    continue  # 无链路 = 该 pair 不可行
                costs = self.perf.phase_costs(request, p, d, link, snapshot, self.env)
                score = (
                    costs.total_s
                    + self.config.w_decode_risk * costs.decode_service_risk_s
                )
                feasible += 1
                if best is None or score < best[0]:
                    best = (score, p.worker_id, d.worker_id, costs)

        if best is None:
            return Rejection(
                reason=RejectionReason.NO_FEASIBLE_PAIR,
                detail="no feasible P/D pair (health / capacity / link)",
            )

        score, p_id, d_id, costs = best
        return ExecutionPlan(
            prefill_worker_id=p_id,
            decode_worker_id=d_id,
            reuse_action=ReuseAction.RECOMPUTE,
            phase_costs=costs,
            breakdown=DecisionBreakdown(
                feasible_candidates=feasible,
                reason=f"joint_pd: {p_id}/{d_id} score={score:.4f}s",
            ),
        )

    def _feasible_prefill(self, snapshot: ClusterSnapshot) -> list[Worker]:
        """健康（非 UNHEALTHY）的 prefill worker。"""
        reports = report_index(snapshot)
        result: list[Worker] = []
        for w in workers_of_role(snapshot, WorkerRole.PREFILL):
            rep = reports.get(w.worker_id)
            if rep is not None and rep.health is HealthStatus.UNHEALTHY:
                continue
            result.append(w)
        return result

    def _feasible_decode(self, request: Request, snapshot: ClusterSnapshot) -> list[Worker]:
        """健康且空闲 KV 足够的 decode worker（未知按不安全处理）。"""
        reports = report_index(snapshot)
        required = self.perf.required_blocks(request)
        result: list[Worker] = []
        for w in workers_of_role(snapshot, WorkerRole.DECODE):
            rep = reports.get(w.worker_id)
            if rep is not None and rep.health is HealthStatus.UNHEALTHY:
                continue
            if rep is None or rep.free_kv_blocks is None or rep.free_kv_blocks < required:
                continue
            result.append(w)
        return result
