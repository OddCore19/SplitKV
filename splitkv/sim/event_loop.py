"""确定性离散事件模拟器（Week 1 / 1.4）。

本模块实现 SplitKV 的时间推进机制：基于 ``heapq`` 的优先级事件队列，以及驱动
它的主循环（:class:`Simulator`）。它是整个模拟实验的地基——策略、性能模型、
故障注入最终都要挂在它上面。

设计要点（务必遵守）：

1. **确定性**：给定相同 workload 与 seed，两次运行必须逐事件一致。
   - 所有随机性通过注入的 ``random.Random`` 实例产生，禁止调用全局 ``random.*``。
   - 事件队列对"同一时间戳"的事件用单调递增的 ``seq`` 做 tiebreaker，保证弹出
     顺序只依赖插入顺序，与堆内部实现无关。

2. **时间注入**：模拟时钟 ``Simulator.now`` 是唯一时间来源，事件只携带相对
   delay，绝不读取 wall clock（禁用 ``time.time()`` / ``datetime.now()``）。

3. **决策与执行分离**：Simulator 在决策点把当前运行态打包成不可变的
   :class:`ClusterSnapshot` 交给 :class:`SchedulingPolicy`，拿到
   :class:`ExecutionPlan` 后再推进状态。这与真实 Gateway 的 seam 完全一致，
   因此策略可以无改动地复用到 SGLang Adapter。

TODO(week1.4)：实现 EventQueue 各方法、Simulator.run 主循环与各事件 handler。
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Optional

from ..core.domain import (
    CacheObservation,
    CacheReadiness,
    CacheTier,
    ClusterSnapshot,
    ExecutionPlan,
    HealthStatus,
    LifecycleState,
    Link,
    Rejection,
    RejectionReason,
    Request,
    Reservation,
    Timestamp,
    Worker,
    WorkerReport,
)
from ..core.environment import Environment
from ..core.interface import SchedulingPolicy
from ..core.performance import AnalyticPerformanceModel, PerformanceModel


class EventKind(str, Enum):
    """事件类型。

    Week 1 的最小闭环只需 ``REQUEST_ARRIVAL`` + ``PREFILL_COMPLETE`` +
    ``DECODE_COMPLETE``；``TRANSFER_COMPLETE`` 与 ``LEASE_EXPIRY`` 留到
    Week 2（P/D 分离、reservation 语义）再真正驱动。
    """

    REQUEST_ARRIVAL = "request_arrival"
    PREFILL_COMPLETE = "prefill_complete"
    TRANSFER_COMPLETE = "transfer_complete"
    DECODE_COMPLETE = "decode_complete"
    LEASE_EXPIRY = "lease_expiry"
    CANCEL_REQUEST = "cancel_request"  # 外部取消 / 超时（2.4）
    WORKER_FAILURE = "worker_failure"  # 故障注入（2.5）


# 三级缓存层级顺序（L1 -> L2 -> L3），用于 LRU 降级
_CACHE_TIERS = (CacheTier.L1_GPU, CacheTier.L2_CPU, CacheTier.L3_EXTERNAL)


class Metrics:
    def __init__(self) -> None:
        self.completions: list[CompletionRecord] = []   # 每条请求一条
        # 后续 Week 3/4 再挂 cache/recompute/transfer/decision-latency 等累加器


@dataclass(frozen=True, slots=True)
class Event:
    """一个待处理事件。

    - ``time``：事件发生的绝对模拟时间（由 ``Simulator.now + delay`` 计算）。
    - ``seq``：全局单调递增的事件序号，用于同一 ``time`` 下的确定性 tiebreak。
    - ``kind``：事件类型。
    - ``request_id``：关联请求 id；无请求的事件（如某些 lease expiry）可为 None。
    - ``generation``：尝试代际；handler 用它丢弃陈旧事件（重试后旧事件不得生效）。
    - ``payload``：额外数据，如 arrival 事件的 :class:`Request` 对象。
    """

    time: Timestamp
    seq: int
    kind: EventKind
    request_id: Optional[str]
    generation: int = 0
    payload: Any = None

    def __lt__(self, other: Event) -> bool:
        """heapq 依赖的排序：先比时间，再比序号，保证同刻事件按插入顺序弹出。"""
        return (self.time, self.seq) < (other.time, other.seq)


class EventQueue:
    """基于 ``heapq`` 的最小堆事件队列。

    唯一需要额外处理的是同刻 tiebreak：每次 push 分配一个全局递增的 ``seq``，
    并借助 :meth:`Event.__lt__` 保证 (time, seq) 全序且确定。
    """

    def __init__(self) -> None:
        self._heap: list[Event] = []
        self._seq: int = 0  # 单调递增的事件序号，用于同刻 tiebreak

    def push(
        self,
        time: Timestamp,
        kind: EventKind,
        request_id: Optional[str] = None,
        payload: Any = None,
        generation: int = 0,
    ) -> None:
        """插入事件，自动分配全局递增的 seq。"""
        event = Event(time, self._seq, kind, request_id, generation, payload)
        heapq.heappush(self._heap, event)
        self._seq += 1

    def pop(self) -> Event:
        """弹出时间最早（同刻则 seq 最小）的事件。空队列时抛异常。"""
        return heapq.heappop(self._heap)

    def peek(self) -> Event:
        """查看下一个事件但不弹出（主循环判断截止时间用）。"""
        return self._heap[0]

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        """队列非空返回 True（供 ``while self.queue`` 使用）。"""
        return bool(self._heap)


@dataclass
class WorkerState:
    """worker 的动态运行态（**可变**，非 frozen）。

    这是 ``WorkerReport`` 的"事实源"：:meth:`Simulator.snapshot` 在决策点把每个
    WorkerState 投影成不可变的 ``WorkerReport``。演化发生在各事件 handler 中
    （如 arrival 增加 ``queued_prompt_tokens``，decode 增加 ``active_requests``）。

    静态信息（role/model/容量）在 :class:`Worker` 里，不重复存。
    """

    health: HealthStatus = HealthStatus.HEALTHY
    active_requests: int = 0
    queued_prompt_tokens: int = 0
    prefill_tokens_per_s: Optional[float] = None
    decode_tokens_per_s: Optional[float] = None
    free_kv_blocks: Optional[int] = None
    transfer_queue_depth: int = 0


@dataclass
class RequestState:
    """请求的运行态（**可变**，非 frozen）。

    ``self.requests[request_id]`` 存的是本类型，不是 :class:`Request`。它持有
    不可变的请求描述 + 生命周期进度。

    演化发生在各事件 handler 中：如 arrival 注册时记录 ``arrival_time`` 与
    初始 state，prefill 完成时更新 ``prefill_*`` 与 state。

    ``Request`` 本身不变；需要描述时从 ``req_state.request`` 取。
    """

    request: Request  # 不可变的请求描述
    state: LifecycleState = LifecycleState.QUEUED
    arrival_time: Timestamp = 0.0
    prefill_worker_id: Optional[str] = None
    decode_worker_id: Optional[str] = None
    prefill_start: Optional[Timestamp] = None
    prefill_end: Optional[Timestamp] = None
    decode_start: Optional[Timestamp] = None
    decode_end: Optional[Timestamp] = None
    generation: int = 0  # 重试代际（Week 2）


@dataclass
class CompletionRecord:
    request_id: str
    outcome: str              # "completed" | "rejected"
    ttft_s: Optional[float] = None
    tpot_s: Optional[float] = None
    total_s: Optional[float] = None
    prefill_s: Optional[float] = None
    decode_s: Optional[float] = None
    prefill_worker_id: Optional[str] = None
    decode_worker_id: Optional[str] = None
    reject_reason: Optional[RejectionReason] = None   # 拒绝时填
    arrival_time: Timestamp = 0.0


class Simulator:
    """确定性离散事件模拟器主循环。

    职责：

    - 持有模拟时钟 ``now`` 与 :class:`EventQueue`；
    - 维护集群**运行态**（worker 队列/容量、缓存、在途传输、租约）——这是
      "可变的运行态"，区别于 ``domain.py`` 里的不可变快照；
    - 在决策点把运行态打包成 :class:`ClusterSnapshot` 交给 ``policy``，再按
      返回的 plan 推进状态；
    - 收集指标（TTFT/TPOT、命中率等，1.6 补全）。

    Week 1 目标：跑通 request arrival → 决策 → (简化) prefill → decode →
    terminal 的最小闭环，并用 Round Robin / Least Queue 输出基本指标。
    """

    def __init__(
        self,
        policy: SchedulingPolicy,
        env: Environment,
        perf_model: Optional[PerformanceModel] = None,
        seed: int = 0,
        lease_ttl: float = 30.0,
        request_timeout: Optional[float] = None,
    ) -> None:
        """构造模拟器。

        Args:
            policy: 调度策略（纯决策，见 interface.py）。
            env: 部署环境（来自 config loader，静态，运行时不变）。
            perf_model: 性能模型（可插拔，默认最简解析式）。框架差异封装在此。
            seed: 随机种子，保证确定性可复现。
            lease_ttl: decode reservation 的租约时长（秒），供过期回收（2.4）。
            request_timeout: 请求端到端超时（秒）；None 表示不设超时。

        运行态（可变）在事件 handler 中演化，``snapshot()`` 只做投影。
        """
        self.policy = policy
        self.env = env
        self.perf: PerformanceModel = perf_model or AnalyticPerformanceModel()
        self.now: Timestamp = 0.0
        self.queue = EventQueue()
        self.rng = random.Random(seed)
        self.lease_ttl = lease_ttl
        self.request_timeout = request_timeout

        # 静态环境（来自 config loader，运行时不变）
        self.workers: dict[str, Worker] = {w.worker_id: w for w in env.workers}
        self.links: list[Link] = list(env.links)

        # 动态运行态：free_kv_blocks 用 Worker.max_kv_blocks 初始化（decode 容量）
        self.worker_state: dict[str, WorkerState] = {
            wid: WorkerState(free_kv_blocks=w.max_kv_blocks)
            for wid, w in self.workers.items()
        }
        self.cache_entries: dict[tuple[str, str], CacheObservation] = {}
        # LRU 时间戳：key=(worker_id, prefix_id) -> 最近访问时间
        self._cache_lru: dict[tuple[str, str], Timestamp] = {}
        self._cache_generation: int = 0

        self.requests: dict[str, RequestState] = {}
        self.reservations: dict[str, Reservation] = {}
        self.transfers: dict[str, object] = {}
        self.metrics = Metrics()

    def schedule(
        self,
        delay: Timestamp,
        kind: EventKind,
        request_id: Optional[str] = None,
        payload: Any = None,
        generation: int = 0,
    ) -> None:
        """在 ``self.now + delay`` 插入一个事件（delay 为相对时间）。"""
        self.queue.push(self.now + delay, kind, request_id, payload, generation)

    def snapshot(self) -> ClusterSnapshot:
        """把当前运行态打包成不可变快照，供策略做决策。

        这是"决策与执行分离"的关键：策略只读快照，不触碰运行态；单个快照不可变，在策略读取时不会被修改。
        静态 ``Worker`` 来自配置，动态 ``WorkerReport`` 由运行态构造，
        ``observed_at=self.now``。
        """
        worker_reports = tuple(
            WorkerReport(
                worker_id=wid,
                health=wst.health,
                active_requests=wst.active_requests,
                queued_prompt_tokens=wst.queued_prompt_tokens,
                prefill_tokens_per_s=wst.prefill_tokens_per_s,
                decode_tokens_per_s=wst.decode_tokens_per_s,
                free_kv_blocks=wst.free_kv_blocks,
                transfer_queue_depth=wst.transfer_queue_depth,
                observed_at=self.now,
            )
            for wid, wst in self.worker_state.items()
        )

        shot = ClusterSnapshot(
            workers=tuple(self.workers.values()),
            reports=worker_reports,
            cache=tuple(self.cache_entries.values()),
            links=tuple(self.links),
            observed_at=self.now,
        )
        return shot

    def run(self, until: Timestamp) -> None:
        """主循环：反复弹出最早事件并分发给对应 handler。

        伪代码：:

            while self.queue and self.queue.peek().time <= until:
                event = self.queue.pop()
                self.now = event.time       # 每次 pop 后推进模拟时钟
                self._dispatch(event)

        注意：不要直接 ``self.now += event.time``，event.time 已是绝对时间。
        """
        while self.queue and self.queue.peek().time <= until:
            event = self.queue.pop()
            self.now = event.time       # 每次 pop 后推进模拟时钟
            self._dispatch(event)
        self.now = until

    def inject_worker_failure(self, worker_id: str) -> None:
        """故障注入（2.5）：在 ``now`` 触发一个 worker 故障事件。"""
        self.schedule(
            delay=0.0,
            kind=EventKind.WORKER_FAILURE,
            request_id=None,
            payload=worker_id,
        )

    def _dispatch(self, event: Event) -> None:
        handler = {
            EventKind.REQUEST_ARRIVAL: self._on_request_arrival,
            EventKind.PREFILL_COMPLETE: self._on_prefill_complete,
            EventKind.TRANSFER_COMPLETE: self._on_transfer_complete,
            EventKind.DECODE_COMPLETE: self._on_decode_complete,
            EventKind.LEASE_EXPIRY: self._on_lease_expiry,
            EventKind.CANCEL_REQUEST: self._on_cancel_request,
            EventKind.WORKER_FAILURE: self._on_worker_failure,
        }.get(event.kind)
        if handler is None:
            raise ValueError(f"Unknown event kind: {event.kind}")
        handler(event)

    def _live_state(self, event: Event) -> Optional[RequestState]:
        """返回仍应处理该事件的请求运行态；陈旧/终态事件返回 None。

        重试会递增 generation，因此旧代际的完成/取消事件必须被丢弃。
        """
        req_state = self.requests.get(event.request_id) if event.request_id else None
        if req_state is None:
            return None
        if req_state.state is LifecycleState.TERMINAL:
            return None
        if event.generation != req_state.generation:
            return None
        return req_state

    # ---- 事件 handlers：每个负责一次状态迁移，Week 2 再补全 transfer/lease ----

    def _on_request_arrival(self, event: Event) -> None:
        """新请求到达。

        流程：从 ``event.payload`` 取 Request → 调 ``self.policy.schedule(request,
        self.snapshot())`` → 若返回 ExecutionPlan 则推进到 prefill 并调度
        ``PREFILL_COMPLETE``；若返回 Rejection 则记录并终止该请求。
        """
        request = event.payload
        req_state = self.requests.get(request.request_id)
        if req_state is None:
            req_state = RequestState(
                request=request, arrival_time=self.now, generation=event.generation
            )
            self.requests[request.request_id] = req_state
        else:
            # 重试：保留逻辑身份与原始 arrival_time，重置生命周期并采用新代际
            req_state.generation = event.generation
            req_state.state = LifecycleState.QUEUED
            req_state.prefill_worker_id = None
            req_state.decode_worker_id = None
            req_state.prefill_start = None
            req_state.prefill_end = None
            req_state.decode_start = None
            req_state.decode_end = None

        # 可选超时：到点触发取消（2.4）
        if self.request_timeout is not None:
            self.schedule(
                delay=self.request_timeout,
                kind=EventKind.CANCEL_REQUEST,
                request_id=request.request_id,
                payload="timeout",
                generation=req_state.generation,
            )

        result = self.policy.schedule(request, self.snapshot())
        if isinstance(result, ExecutionPlan):
            # 防 orphan：先在 decode worker 上 commit 预留，成功才启动 prefill
            if not self._commit_reservation(request, result):
                self._record_rejection(
                    request,
                    Rejection(
                        reason=RejectionReason.OVER_CAPACITY,
                        detail=(
                            f"decode worker {result.decode_worker_id} "
                            "has insufficient/unknown KV capacity"
                        ),
                    ),
                )
                return
            # 推进到 prefill 并调度 PREFILL_COMPLETE
            req_state.prefill_worker_id = result.prefill_worker_id
            req_state.decode_worker_id = result.decode_worker_id
            req_state.state = LifecycleState.DECODE_RESERVED  # 预留已 commit
            # CACHE_LOOKUP 是 Week 3 的缓存查找；这里直通，prefill 立即开始
            req_state.state = LifecycleState.PREFILLING
            req_state.prefill_start = self.now
            prefill_time = self.perf.prefill_seconds(
                request, self.workers[result.prefill_worker_id], self.env
            )
            self.schedule(
                delay=prefill_time,
                kind=EventKind.PREFILL_COMPLETE,
                request_id=request.request_id,
                generation=req_state.generation,
            )
        elif isinstance(result, Rejection):
            # 记录拒绝并终止请求
            self._record_rejection(request, result)
        else:
            raise ValueError(f"Unknown scheduling result: {result}")

    def _on_prefill_complete(self, event: Event) -> None:
        """prefill 完成 → 进入 TRANSFERRING，调度 KV 传输（``TRANSFER_COMPLETE``）。"""
        req_state = self._live_state(event)
        if req_state is None:
            return
        req_state.prefill_end = self.now
        # 缓存准入：prefill 完成，前缀 KV 现已驻留该 prefill worker
        self._admit_prefix(req_state.prefill_worker_id, req_state.request)
        req_state.state = LifecycleState.TRANSFERRING
        p_worker = self.workers[req_state.prefill_worker_id]
        d_worker = self.workers[req_state.decode_worker_id]
        link = self._find_link(req_state.prefill_worker_id, req_state.decode_worker_id)
        # 策略已保证链路存在；防御性回退为 0（异常路径由 2.5 故障注入覆盖）
        transfer_time = (
            self.perf.transfer_seconds(
                req_state.request, p_worker, d_worker, link, self.env
            )
            if link is not None
            else 0.0
        )
        self.schedule(
            delay=transfer_time,
            kind=EventKind.TRANSFER_COMPLETE,
            request_id=event.request_id,
            generation=req_state.generation,
        )

    def _on_transfer_complete(self, event: Event) -> None:
        """KV 传输完成 → DECODE_READY → DECODING，调度 decode。"""
        req_state = self._live_state(event)
        if req_state is None:
            return
        req_state.state = LifecycleState.DECODE_READY
        req_state.decode_start = self.now
        req_state.state = LifecycleState.DECODING
        decode_time = self.perf.decode_seconds(
            req_state.request, self.workers[req_state.decode_worker_id], self.env
        )
        self.schedule(
            delay=decode_time,
            kind=EventKind.DECODE_COMPLETE,
            request_id=event.request_id,
            generation=req_state.generation,
        )

    def _on_decode_complete(self, event: Event) -> None:
        """decode 完成：请求进入 terminal，释放资源，记录 TTFT/TPOT 指标。"""
        req_state = self._live_state(event)
        if req_state is None:
            return
        req_state.state = LifecycleState.TERMINAL
        req_state.decode_end = self.now
        # 记录 TTFT/TPOT 指标
        self._record_completion(req_state)
        # 显式释放请求持有的所有资源
        self._terminate(event.request_id)

    def _on_cancel_request(self, event: Event) -> None:
        """取消 / 超时（2.4）：从任意非终态终止请求并清理资源。"""
        req_state = self._live_state(event)
        if req_state is None:
            return
        outcome = event.payload if isinstance(event.payload, str) else "cancelled"
        req_state.state = LifecycleState.TERMINAL
        self._record_terminated(req_state, outcome)
        self._terminate(event.request_id)

    def _on_lease_expiry(self, event: Event) -> None:
        """租约过期（2.4）：回收过期 reservation，并终止无法继续的请求。"""
        req_state = self._live_state(event)
        if req_state is None:
            return
        reservation = self.reservations.get(event.request_id)
        if reservation is None or reservation.lease_expires_at > self.now:
            return  # 已被正常释放，或尚未真正过期
        req_state.state = LifecycleState.TERMINAL
        self._record_terminated(req_state, "lease_expired")
        self._terminate(event.request_id)

    def _on_worker_failure(self, event: Event) -> None:
        """worker 故障（2.5）：标记 unhealthy，并清理所有受影响请求。

        任一处于 prefill / transfer / decode 的请求，只要其 prefill 或 decode
        worker 是故障 worker，就以 ``worker_failed`` 终止并释放资源。
        """
        worker_id = event.payload
        wst = self.worker_state.get(worker_id)
        if wst is not None:
            wst.health = HealthStatus.UNHEALTHY
        for request_id, req_state in list(self.requests.items()):
            if req_state.state is LifecycleState.TERMINAL:
                continue
            if worker_id in (req_state.prefill_worker_id, req_state.decode_worker_id):
                req_state.state = LifecycleState.TERMINAL
                self._record_terminated(req_state, "worker_failed")
                self._terminate(request_id)

    # ---- reservation 生命周期（2.2）：防 orphan 的系统不变量 ----

    def _commit_reservation(self, request: Request, plan: ExecutionPlan) -> bool:
        """在 ``plan.decode_worker_id`` 上为 request 预留 KV 容量。

        成功：扣减 ``free_kv_blocks`` 并记录 reservation，返回 True。
        失败（容量不足或未知）：返回 False。

        调用方**必须在成功后**才启动 prefill——这就是防 orphan 的核心：
        没有成功预留，就不做昂贵的 prefill 计算。
        """
        need = self.perf.required_blocks(request)
        wst = self.worker_state[plan.decode_worker_id]
        if wst.free_kv_blocks is None or wst.free_kv_blocks < need:
            return False
        wst.free_kv_blocks -= need
        generation = self.requests[request.request_id].generation
        lease_expires_at = self.now + self.lease_ttl
        self.reservations[request.request_id] = Reservation(
            request_id=request.request_id,
            generation=generation,
            decode_worker_id=plan.decode_worker_id,
            kv_blocks=need,
            lease_expires_at=lease_expires_at,
        )
        # 到期若仍未被正常释放，则回收（2.4）
        self.schedule(
            delay=self.lease_ttl,
            kind=EventKind.LEASE_EXPIRY,
            request_id=request.request_id,
            generation=generation,
        )
        return True

    def _release_reservation(self, request_id: str) -> None:
        """释放 request 的 decode 预留并归还 KV 容量（幂等，缺失则无操作）。"""
        reservation = self.reservations.pop(request_id, None)
        if reservation is None:
            return
        wst = self.worker_state[reservation.decode_worker_id]
        if wst.free_kv_blocks is not None:
            wst.free_kv_blocks += reservation.kv_blocks

    def _terminate(self, request_id: str) -> None:
        """显式释放请求持有的所有资源（幂等）。

        这是 PRD 要求的"资源清理是显式的，而非副作用"的落点：completion /
        rejection / 未来的 cancel / failure 都统一走这里。2.4+ 若有 transfer
        slot 等资源，也在此回收。
        """
        self._release_reservation(request_id)

    def _retry(self, request_id: str) -> None:
        """重试：释放旧代际资源、递增 generation、重新入队 arrival（2.4）。

        旧代际的完成/取消事件因 generation 不匹配会被 :meth:`_live_state` 丢弃。
        """
        req_state = self.requests.get(request_id)
        if req_state is None or req_state.state is LifecycleState.TERMINAL:
            return
        self._terminate(request_id)
        req_state.generation += 1
        req_state.state = LifecycleState.QUEUED
        self.schedule(
            delay=0.0,
            kind=EventKind.REQUEST_ARRIVAL,
            request_id=request_id,
            payload=req_state.request,
            generation=req_state.generation,
        )

    def _find_link(self, src_id: str, dst_id: str) -> Optional[Link]:
        """查找 ``src_id -> dst_id`` 的链路；无则返回 None。"""
        for link in self.links:
            if link.src_id == src_id and link.dst_id == dst_id:
                return link
        return None

    # ---- 三级缓存模型（3.1）----

    def _tier_capacity(self, tier: CacheTier) -> int:
        cc = self.env.cache_config
        if tier is CacheTier.L1_GPU:
            return cc.l1_capacity_blocks
        if tier is CacheTier.L2_CPU:
            return cc.l2_capacity_blocks
        return cc.l3_capacity_blocks

    def _entries_in_tier(self, worker_id: str, tier: CacheTier) -> list[str]:
        return [
            prefix_id
            for (wid, prefix_id), obs in self.cache_entries.items()
            if wid == worker_id and obs.tier is tier
        ]

    def _make_room(self, worker_id: str, tier: CacheTier) -> bool:
        """确保该 tier 有空位；满则把 LRU 条目降级到下一级（L3 满则淘汰）。"""
        capacity = self._tier_capacity(tier)
        if capacity <= 0:
            return False
        while len(self._entries_in_tier(worker_id, tier)) >= capacity:
            entries = self._entries_in_tier(worker_id, tier)
            if not entries:
                return False
            victim = min(
                entries, key=lambda pid: self._cache_lru.get((worker_id, pid), 0.0)
            )
            key = (worker_id, victim)
            obs = self.cache_entries[key]
            idx = _CACHE_TIERS.index(tier)
            next_tier = _CACHE_TIERS[idx + 1] if idx + 1 < len(_CACHE_TIERS) else None
            if next_tier is not None and self._make_room(worker_id, next_tier):
                self.cache_entries[key] = replace(
                    obs,
                    tier=next_tier,
                    generation=obs.generation + 1,
                    observed_at=self.now,
                )
                self._cache_lru[key] = self.now
            else:
                del self.cache_entries[key]
                self._cache_lru.pop(key, None)
        return True

    def _insert_cache_entry(
        self, worker_id: str, prefix_id: str, token_length: int
    ) -> None:
        key = (worker_id, prefix_id)
        if key in self.cache_entries:
            self._cache_lru[key] = self.now  # touch：更新 LRU
            return
        if not self._make_room(worker_id, CacheTier.L1_GPU):
            return  # 无缓存容量
        self._cache_generation += 1
        self.cache_entries[key] = CacheObservation(
            worker_id=worker_id,
            prefix_id=prefix_id,
            token_length=token_length,
            tier=CacheTier.L1_GPU,
            readiness=CacheReadiness.RESIDENT,
            generation=self._cache_generation,
            observed_at=self.now,
        )
        self._cache_lru[key] = self.now

    def _admit_prefix(self, worker_id: str, request: Request) -> None:
        """prefill 完成后，把请求的有序前缀 block 准入到该 worker 的缓存。"""
        block_tokens = self.perf.kv_block_tokens
        remaining = request.prompt_length
        for prefix_id in request.prefix_ids:
            if remaining <= 0:
                break
            token_length = min(block_tokens, remaining)
            remaining -= token_length
            self._insert_cache_entry(worker_id, prefix_id, token_length)

    def _record_rejection(self, request: Request, rejection: Rejection) -> None:
        """记录拒绝请求的指标并置为终态（走显式资源清理）。"""
        req_state = self.requests[request.request_id]
        req_state.state = LifecycleState.TERMINAL
        self.metrics.completions.append(
            CompletionRecord(
                request_id=request.request_id,
                outcome="rejected",
                reject_reason=rejection.reason,
                arrival_time=req_state.arrival_time,
            )
        )
        self._terminate(request.request_id)

    def _record_terminated(self, req_state: RequestState, outcome: str) -> None:
        """记录非正常结束（取消 / 超时 / 租约过期）的指标。"""
        self.metrics.completions.append(
            CompletionRecord(
                request_id=req_state.request.request_id,
                outcome=outcome,
                arrival_time=req_state.arrival_time,
            )
        )

    def _record_completion(self, req_state: RequestState) -> None:
        """记录完成请求的指标。

        时间戳守卫统一用 ``is not None`` 判空，避免时间戳恰好为 ``0.0``
        时被 ``if x`` 误判为"无值"。
        """
        has_decode_end = req_state.decode_end is not None
        has_decode_start = req_state.decode_start is not None
        has_prefill = (
            req_state.prefill_end is not None and req_state.prefill_start is not None
        )
        self.metrics.completions.append(
            CompletionRecord(
                request_id=req_state.request.request_id,
                outcome="completed",
                ttft_s=(
                    req_state.decode_start - req_state.arrival_time
                    if has_decode_start
                    else None
                ),
                tpot_s=(
                    (req_state.decode_end - req_state.decode_start)
                    / req_state.request.estimated_output_length
                    if has_decode_end and has_decode_start
                    else None
                ),
                total_s=(
                    req_state.decode_end - req_state.arrival_time
                    if has_decode_end
                    else None
                ),
                prefill_s=(
                    req_state.prefill_end - req_state.prefill_start if has_prefill else None
                ),
                decode_s=(
                    req_state.decode_end - req_state.decode_start
                    if has_decode_end and has_decode_start
                    else None
                ),
                prefill_worker_id=req_state.prefill_worker_id,
                decode_worker_id=req_state.decode_worker_id,
                arrival_time=req_state.arrival_time,
            )
        )


@dataclass(frozen=True, slots=True)
class Arrival:
    """一次请求到达：到达时间 + 不可变请求描述。

    这是"到达流"的统一形态：合成生成器、真实 trace 加载、重放，都产出
    ``list[Arrival]``，Simulator 只消费这一种类型，不关心数据来源。相比匿名
    tuple，它是有语义、可向后兼容扩展（如加 raw trace 元数据）的边界类型。

    ``time`` 是运行时信息，因此放在这里、以及请求的 :class:`RequestState` 里，
    而不是不可变的 :class:`Request` 描述里。
    """

    time: Timestamp
    request: Request


def _sample_length(
    rng: random.Random, mean: int, min_len: int, max_len: int
) -> int:
    """从指数分布采样序列长度并夹在 [min_len, max_len] 内。

    已知均值时指数是最大熵分布，且天然长尾（大量短 + 少量极长），比均匀分布
    更接近真实 prompt/output 长度。Week 4 换 log-normal 或真实 trace 经验分布。
    """
    return max(min_len, min(max_len, int(rng.expovariate(1.0 / mean))))


def generate_workload(
    rng: random.Random,
    num_requests: int,
    arrival_rate: float,
    mean_prompt_length: int,
    mean_output_length: int,
) -> list[Arrival]:
    """生成合成请求到达序列（Week 1 最简 workload）。

    - 到达时间用指数间隔（泊松到达），prompt/output 长度用指数分布并夹区间；
    - 返回 ``list[Arrival]``，Simulator 在 ``run`` 前转成 ``REQUEST_ARRIVAL`` 事件。

    正式的 trace 格式 + 重放（记录 seed 与到达序列，供两策略公平对比）在
    1.6 前后补全。所有随机数必须走传入的 ``rng``。
    """
    arrivals: list[Arrival] = []
    arrival_time = 0.0
    for i in range(num_requests):
        inter_arrival = rng.expovariate(arrival_rate)
        arrival_time += inter_arrival
        prompt_length = _sample_length(rng, mean_prompt_length, 1, 4096)
        output_length = _sample_length(rng, mean_output_length, 1, 1024)
        arrivals.append(
            Arrival(
                time=arrival_time,
                request=Request(
                    request_id=f"req-{i}",
                    prompt_length=prompt_length,
                    prefix_ids=(),
                    estimated_output_length=output_length,
                ),
            )
        )
    return arrivals
