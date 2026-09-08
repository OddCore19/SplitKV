"""SplitKV 调度接口（唯一外部 seam）。

契约：

- ``schedule(request, snapshot)`` 是**纯函数**：相同输入（含 seed）必须返回
  相同结果（确定性）。不发起网络调用、不读取 wall clock、不修改 worker 或
  缓存状态。
- 返回 :class:`ExecutionPlan` 表示接受，返回 :class:`Rejection` 表示拒绝。
- **执行与状态变更分离**：调度只返回 plan，状态变更由调用方接受 plan 之后
  执行。因此同一实现可同时被 Simulator Adapter 与 SGLang Adapter 复用。
- 时间通过 ``ClusterSnapshot.observed_at`` 与成本模型注入，而非读系统时钟。

所有策略（含实验基线）都必须实现 :class:`SchedulingPolicy`，从而保证
消融实验的比较是公平的（见 PRD "User Stories" #20）。
"""

from __future__ import annotations

from typing import Protocol, TypeAlias

from .domain import ClusterSnapshot, ExecutionPlan, Rejection, Request

# 调度决策的联合类型：接受给出执行计划，拒绝给出类型化原因。
SchedulingDecision: TypeAlias = ExecutionPlan | Rejection


class SchedulingPolicy(Protocol):
    """调度策略协议，所有策略（含基线）都必须实现。

    实现要求：

    - 纯函数、确定性、无副作用；
    - 不得读 wall clock，时间通过 ``ClusterSnapshot.observed_at`` 注入；
    - 候选过滤、成本估计、缓存复用决策等实现细节全部内聚在 ``schedule`` 内，
      对外只暴露 plan 或 rejection。
    """

    def schedule(
        self, request: Request, snapshot: ClusterSnapshot
    ) -> SchedulingDecision:
        """根据请求与集群快照返回执行计划或类型化拒绝。

        Args:
            request: 不可变的请求描述。
            snapshot: 决策时点的不可变集群快照。

        Returns:
            ``ExecutionPlan`` 表示接受并给出完整执行计划；
            ``Rejection`` 表示拒绝并给出类型化原因。
        """
        ...
