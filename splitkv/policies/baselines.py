"""基线策略（Week 1 / 1.5）。

实现四种基线，均实现 :class:`splitkv.core.interface.SchedulingPolicy`。它们仅用于
可复现消融实验，不作为项目 novelty（见 PRD "Scope" 一节）。

设计要点（两个必须先想清楚的点）：

1. **load 的口径**：Least Queue / Power of Two 用 **token 数**而非请求数——
   一条 8k prompt 和一条 100 token 的 prompt，负载是 80:1 不是 1:1。prefill 看
   ``WorkerReport.queued_prompt_tokens``，decode 看 ``WorkerReport.free_kv_blocks``
   （decode 是内存瓶颈，不是算力瓶颈）。

2. **随机策略的确定性**：``schedule`` 契约要求确定性，但 Power of Two 需要
   随机抽候选。这里用 **hash 式**（``hash((request_id, observed_at))``）而非
   可变 RNG，守住"策略无状态"的契约，也避免"调用顺序影响结果"。Round Robin
   的计数器是唯一带状态的基线（状态仅在实例内递增，给定构造参数仍可复现）。

每个基线都**独立选 prefill 和 decode**（这正是 SplitKV 要对比的"独立 P/D
选择"行为）；联合 pair 选择是 SplitKV 策略的 novelty，不在本文件。

TODO(week1.5)：实现四个基线策略的 ``schedule`` 方法体。
"""

from __future__ import annotations

from hashlib import md5

from ..core.domain import (
    ClusterSnapshot,
    DecisionBreakdown,
    ExecutionPlan,
    Rejection,
    RejectionReason,
    Request,
    ReuseAction,
    Worker,
    WorkerReport,
    WorkerRole,
)
from ..core.interface import SchedulingDecision, SchedulingPolicy


def _workers_of_role(snapshot: ClusterSnapshot, role: WorkerRole) -> list[Worker]:
    """从快照过滤出指定角色的静态 worker（保序）。"""
    return [w for w in snapshot.workers if w.role is role]


def _report_index(snapshot: ClusterSnapshot) -> dict[str, WorkerReport]:
    """把 reports 一次性转成 ``{worker_id: WorkerReport}``，供 O(1) 查询。

    不要在每个 min/max 的 key 函数里调 O(N) 的线性扫描（那会变成 O(N^2)）。
    每个 ``schedule`` 调用开头建一次索引即可。
    """
    return {r.worker_id: r for r in snapshot.reports}


def _plan(
    prefill_id: str,
    decode_id: str,
    reason: str,
    reuse_action: ReuseAction = ReuseAction.RECOMPUTE,
) -> ExecutionPlan:
    """构造一个最小执行计划。基线不做成本估计（1.6 才接 PerformanceModel），
    也不做 reservation/transfer（Week 2）。"""
    return ExecutionPlan(
        prefill_worker_id=prefill_id,
        decode_worker_id=decode_id,
        reuse_action=reuse_action,
        breakdown=DecisionBreakdown(reason=reason),
    )


class RoundRobin(SchedulingPolicy):
    """Round Robin：每个角色按序轮转，忽略负载与缓存。

    是"最笨"的下界基线。持有两个计数器（prefill/decode 各一），是唯一带
    状态的基线。
    """

    def __init__(self) -> None:
        self._prefill_seq = 0
        self._decode_seq = 0

    def schedule(self, request: Request, snapshot: ClusterSnapshot) -> SchedulingDecision:
        # TODO(你来实现)：
        # 1. 取 prefill worker 列表，选 self._prefill_seq % len(...) 那个，再 += 1
        # 2. 同理选 decode worker（用 self._decode_seq）
        # 3. 若无 prefill 或无 decode，返回 Rejection(RejectionReason.NO_FEASIBLE_PAIR)
        # 4. 返回 _plan(prefill_id, decode_id, reason="round_robin")
        prefill_workers = _workers_of_role(snapshot, WorkerRole.PREFILL)
        pw_idx = self._prefill_seq % len(prefill_workers) if prefill_workers else None
        self._prefill_seq += 1
        prefill_id = prefill_workers[pw_idx].worker_id if pw_idx is not None else None

        decode_workers = _workers_of_role(snapshot, WorkerRole.DECODE)
        dw_idx = self._decode_seq % len(decode_workers) if decode_workers else None
        self._decode_seq += 1
        decode_id = decode_workers[dw_idx].worker_id if dw_idx is not None else None

        if prefill_id is None or decode_id is None:
            return Rejection(reason=RejectionReason.NO_FEASIBLE_PAIR)

        return _plan(prefill_id, decode_id, reason="round_robin")

        # raise NotImplementedError


class PowerOfTwo(SchedulingPolicy):
    """Power of Two（随机二选一，hash 式）。

    经典 power-of-two-choices：随机抽 2 个候选，选负载更轻者。随机源用 hash
    （而非 RNG）以保证无状态、确定性。
    """
    @staticmethod
    def _stable_hash(obj) -> int:
        return int(md5(repr(obj).encode()).hexdigest(), 16)

    def schedule(self, request: Request, snapshot: ClusterSnapshot) -> SchedulingDecision:
        prefill_workers = _workers_of_role(snapshot, WorkerRole.PREFILL)
        decode_workers = _workers_of_role(snapshot, WorkerRole.DECODE)
        if not prefill_workers or not decode_workers:
            return Rejection(reason=RejectionReason.NO_FEASIBLE_PAIR)

        reports = _report_index(snapshot)
        h0 = self._stable_hash((request.request_id, snapshot.observed_at, 0))
        h1 = self._stable_hash((request.request_id, snapshot.observed_at, 1))

        # 每个角色抽两个候选索引；冲突时错开一位（此时列表必非空，索引必为 int）
        pw_cand1 = h0 % len(prefill_workers)
        pw_cand2 = h1 % len(prefill_workers)
        if pw_cand1 == pw_cand2 and len(prefill_workers) > 1:
            pw_cand2 = (pw_cand1 + 1) % len(prefill_workers)

        dw_cand1 = h0 % len(decode_workers)
        dw_cand2 = h1 % len(decode_workers)
        if dw_cand1 == dw_cand2 and len(decode_workers) > 1:
            dw_cand2 = (dw_cand1 + 1) % len(decode_workers)

        # prefill：选 queued_prompt_tokens 较小者
        pw1_id = prefill_workers[pw_cand1].worker_id
        pw2_id = prefill_workers[pw_cand2].worker_id
        rep1, rep2 = reports.get(pw1_id), reports.get(pw2_id)
        q1 = rep1.queued_prompt_tokens if rep1 and rep1.queued_prompt_tokens is not None else float("inf")
        q2 = rep2.queued_prompt_tokens if rep2 and rep2.queued_prompt_tokens is not None else float("inf")
        prefill_id = pw1_id if q1 <= q2 else pw2_id

        # decode：选 free_kv_blocks 较大者（越空越好）
        dw1_id = decode_workers[dw_cand1].worker_id
        dw2_id = decode_workers[dw_cand2].worker_id
        rep1, rep2 = reports.get(dw1_id), reports.get(dw2_id)
        f1 = rep1.free_kv_blocks if rep1 and rep1.free_kv_blocks is not None else float("-inf")
        f2 = rep2.free_kv_blocks if rep2 and rep2.free_kv_blocks is not None else float("-inf")
        decode_id = dw1_id if f1 >= f2 else dw2_id

        return _plan(prefill_id, decode_id, reason="power_of_two")


class LeastQueue(SchedulingPolicy):
    """Least Queue：纯负载感知，忽略缓存。

    prefill 选 queued_prompt_tokens 最小者；decode 选 free_kv_blocks 最多者。
    """

    def schedule(self, request: Request, snapshot: ClusterSnapshot) -> SchedulingDecision:
        # TODO(你来实现)：
        # 1. 遍历所有 prefill worker，按 queued_prompt_tokens 取最小（缺报告按 +inf）
        # 2. 遍历所有 decode worker，按 free_kv_blocks 取最大（缺报告按 -inf）
        # 3. 无 worker 则 Rejection；否则 _plan(...)
        prefill_workers = _workers_of_role(snapshot, WorkerRole.PREFILL)
        decode_workers = _workers_of_role(snapshot, WorkerRole.DECODE)
        reports = _report_index(snapshot)

        pw_idx = None
        dw_idx = None

        if prefill_workers:
            def _pw_load(w: Worker) -> float:
                rep = reports.get(w.worker_id)
                if rep and rep.queued_prompt_tokens is not None:
                    return float(rep.queued_prompt_tokens)
                return float("inf")

            pw_idx = min(range(len(prefill_workers)), key=lambda i: _pw_load(prefill_workers[i]))

        if decode_workers:
            def _dw_load(w: Worker) -> float:
                rep = reports.get(w.worker_id)
                if rep and rep.free_kv_blocks is not None:
                    return float(rep.free_kv_blocks)
                return float("-inf")

            dw_idx = max(range(len(decode_workers)), key=lambda i: _dw_load(decode_workers[i]))

        prefill_id = prefill_workers[pw_idx].worker_id if pw_idx is not None else None
        decode_id = decode_workers[dw_idx].worker_id if dw_idx is not None else None

        if prefill_id is None or decode_id is None:
            return Rejection(reason=RejectionReason.NO_FEASIBLE_PAIR)

        return _plan(prefill_id, decode_id, reason="least_queue")


class CacheAware(SchedulingPolicy):
    """近似 Cache Aware：缓存亲和，忽略负载。

    选已缓存"最长匹配前缀"的 prefill worker；decode 退化到任意（轮转或首个）。
    "近似"指快照里的 cache 观测是近似值：无精确 reusable_tokens 时降级为
    不含缓存偏好。
    """

    def schedule(self, request: Request, snapshot: ClusterSnapshot) -> SchedulingDecision:
        # TODO(你来实现)：
        # 1. 在 snapshot.cache 里找与 request.prefix_ids 匹配、且 reusable_tokens
        #    最大的 prefill worker（匹配逻辑 Week 3 再精确化，这里先用最大
        #    reusable_tokens 做近似）
        # 2. 无缓存命中时退化：prefill 取首个 worker
        # 3. decode 取首个 worker（Week 1 不做 decode 缓存感知）
        # 4. 无 worker 则 Rejection；否则 _plan(...)
        prefill_workers = _workers_of_role(snapshot, WorkerRole.PREFILL)
        pw_ids = [w.worker_id for w in prefill_workers]
        prefix_matched_obs = [obs for obs in snapshot.cache if obs.worker_id in pw_ids and obs.reusable_tokens is not None]
        # TODO: 3.x 细化token级排序
        if prefix_matched_obs:
            prefill_id = max(prefix_matched_obs, key=lambda ob: ob.reusable_tokens).worker_id
        else:
            prefill_id = prefill_workers[0].worker_id if prefill_workers else None
        # TODO: 3.x 细化 decode 选择策略，例如考虑缓存命中或负载情况
        decode_workers = _workers_of_role(snapshot, WorkerRole.DECODE)
        decode_id = decode_workers[0].worker_id if decode_workers else None

        if prefill_id is None or decode_id is None:
            return Rejection(reason=RejectionReason.NO_FEASIBLE_PAIR)

        return _plan(prefill_id, decode_id, reason="cache_aware")
