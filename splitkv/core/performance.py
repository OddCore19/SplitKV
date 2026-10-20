"""性能模型（Week 1 / 1.6 起，Week 2 / 2.1 扩展）。

本模块定义"给定请求、放置与设备参数，估算各阶段耗时/成本"的接口与最简实现。
它是 **"支持不同推理框架"的关键 seam**：SGLang / vLLM 的差异（批处理语义、KV
传输后端、缓存行为）封装在 ``PerformanceModel`` 实现里，Simulator 与策略只依赖
接口。

两类方法：

- ``prefill_seconds`` / ``decode_seconds``：单 worker 上的阶段耗时，供 Simulator
  推进事件时间；
- ``required_blocks`` / ``phase_costs``：容量换算与分阶段成本，供策略（如
  :class:`~splitkv.policies.joint.JointPD`）做联合打分。

所有估计都应可暴露、可对比预测值与观测值（见 PRD "Primary risks" 第 4 条）。
"""

from __future__ import annotations

from typing import Protocol

from .domain import CacheTier, ClusterSnapshot, Link, PhaseCostEstimate, Request, Worker
from .environment import Environment
from .cache import cache_readiness_seconds, reusable_tokens

# 架构相关常量（Week 4 用真实 profile 校准；将来可移入 Environment/Config）。
KV_BLOCK_TOKENS = 16
KV_BYTES_PER_TOKEN = 128 * 1024


class PerformanceModel(Protocol):
    """阶段耗时/成本估计接口。

    实现必须**纯函数、确定性**、无 I/O；结果只由传入的 ``request`` / ``worker``
    / ``link`` / ``snapshot`` / ``env`` 决定。不同推理框架各提供一个实现。
    """

    kv_block_tokens: int  # KV block 的 token 粒度（缓存准入/容量换算共用）

    def prefill_seconds(
        self, request: Request, worker: Worker, env: Environment
    ) -> float:
        """估算在 ``worker`` 上完成 ``request`` 的 prefill 所需秒数。"""
        ...

    def decode_seconds(
        self, request: Request, worker: Worker, env: Environment
    ) -> float:
        """估算在 ``worker`` 上完成 ``request`` 的 decode 所需秒数。"""
        ...

    def transfer_seconds(
        self,
        request: Request,
        prefill_worker: Worker,
        decode_worker: Worker,
        link: Link,
        env: Environment,
    ) -> float:
        """估算 P→D 的 KV 传输所需秒数。

        单独成方法（而非只藏在 ``phase_costs`` 里），便于后续对传输行为
        （握手、在途争用、分块流水线等）做更细致的建模，也供 Simulator 推进
        ``TRANSFER_COMPLETE`` 事件时间。
        """
        ...

    def required_blocks(self, request: Request) -> int:
        """估算 ``request`` 需要占用的 KV block 数（供容量过滤/预留）。"""
        ...

    def phase_costs(
        self,
        request: Request,
        prefill_worker: Worker,
        decode_worker: Worker,
        link: Link,
        snapshot: ClusterSnapshot,
        env: Environment,
    ) -> PhaseCostEstimate:
        """估算 ``(prefill_worker, decode_worker)`` 这一对的分阶段成本。

        ``link`` 是该 P→D 的传输链路（调用方已保证存在）。
        """
        ...


class AnalyticPerformanceModel:
    """最简解析式模型：耗时 = token 数 / 设备速率。

    速率取自设备预设（``env.devices[worker.device]``），因此"配置 → 性能模型 →
    模拟时间"闭环。队列/传输用快照里的运行态做线性估计；缓存就绪、批处理等
    修正留到后续里程碑。
    """

    def __init__(
        self,
        kv_block_tokens: int = KV_BLOCK_TOKENS,
        kv_bytes_per_token: int = KV_BYTES_PER_TOKEN,
    ) -> None:
        self.kv_block_tokens = kv_block_tokens
        self.kv_bytes_per_token = kv_bytes_per_token

    def prefill_seconds(
        self, request: Request, worker: Worker, env: Environment
    ) -> float:
        rate = env.devices[worker.device].prefill_tokens_per_s
        return request.prompt_length / rate

    def decode_seconds(
        self, request: Request, worker: Worker, env: Environment
    ) -> float:
        rate = env.devices[worker.device].decode_tokens_per_s
        return request.estimated_output_length / rate

    def transfer_seconds(
        self,
        request: Request,
        prefill_worker: Worker,
        decode_worker: Worker,
        link: Link,
        env: Environment,
    ) -> float:
        # 目前只按"KV 字节 / 链路带宽 + 固定时延"；worker 参数预留给后续
        # 更细致的建模（如在途争用、分块流水线、按设备 NIC 差异）。
        kv_bytes = request.prompt_length * self.kv_bytes_per_token
        return kv_bytes / link.bandwidth_bytes_per_s + link.latency_s

    def required_blocks(self, request: Request) -> int:
        total_tokens = request.prompt_length + request.estimated_output_length
        return (total_tokens + self.kv_block_tokens - 1) // self.kv_block_tokens

    def phase_costs(
        self,
        request: Request,
        prefill_worker: Worker,
        decode_worker: Worker,
        link: Link,
        snapshot: ClusterSnapshot,
        env: Environment,
    ) -> PhaseCostEstimate:
        reports = {r.worker_id: r for r in snapshot.reports}
        p_rep = reports.get(prefill_worker.worker_id)
        d_rep = reports.get(decode_worker.worker_id)
        p_rate = env.devices[prefill_worker.device].prefill_tokens_per_s
        d_rate = env.devices[decode_worker.device].decode_tokens_per_s

        prefill_queue_s = (
            p_rep.queued_prompt_tokens / p_rate
            if p_rep and p_rep.queued_prompt_tokens
            else 0.0
        )
        # 缓存复用：减少 prefill 计算量，并为非 L1 命中计入 prefetch 等待
        cache_obs = tuple(
            o for o in snapshot.cache if o.worker_id == prefill_worker.worker_id
        )
        reuse = reusable_tokens(request, cache_obs)
        cache_readiness_s = cache_readiness_seconds(
            request,
            cache_obs,
            {
                CacheTier.L1_GPU: env.cache_config.l1_restore_s,
                CacheTier.L2_CPU: env.cache_config.l2_restore_s,
                CacheTier.L3_EXTERNAL: env.cache_config.l3_restore_s,
            },
        )
        prefill_compute_s = max(0, request.prompt_length - reuse) / p_rate
        kv_transfer_s = self.transfer_seconds(
            request, prefill_worker, decode_worker, link, env
        )
        # decode 排队代理：每个在前的活跃请求约占本请求 1 份输出时长
        decode_queue_s = (
            d_rep.active_requests * request.estimated_output_length / d_rate
            if d_rep and d_rep.active_requests
            else 0.0
        )
        return PhaseCostEstimate(
            prefill_queue_s=prefill_queue_s,
            cache_readiness_s=cache_readiness_s,
            prefill_compute_s=prefill_compute_s,
            kv_transfer_s=kv_transfer_s,
            decode_queue_s=decode_queue_s,
            decode_service_risk_s=self._decode_service_risk(request, d_rep),
        )

    def _decode_service_risk(self, request: Request, d_rep) -> float:
        """容量压力风险：空闲 KV 越不足越高，范围 [0, 1]。

        缺少遥测时按高风险（1.0）保守处理。
        """
        if d_rep is None or d_rep.free_kv_blocks is None:
            return 1.0
        required = self.required_blocks(request)
        if required <= 0:
            return 0.0
        return max(0.0, (required - d_rep.free_kv_blocks) / required)
