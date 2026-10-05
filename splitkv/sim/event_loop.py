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
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from ..core.domain import (
    CacheObservation,
    ClusterSnapshot,
    ExecutionPlan,
    HealthStatus,
    LifecycleState,
    Link,
    Rejection,
    RejectionReason,
    Request,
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
    - ``payload``：额外数据，如 arrival 事件的 :class:`Request` 对象。
    """

    time: Timestamp
    seq: int
    kind: EventKind
    request_id: Optional[str]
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
    ) -> None:
        """插入事件，自动分配全局递增的 seq。

        提示：构造 ``Event(time, self._seq, kind, request_id, payload)``，
        ``heapq.heappush(self._heap, ev)``，然后 ``self._seq += 1``。
        """
        event = Event(time, self._seq, kind, request_id, payload)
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
    ) -> None:
        """构造模拟器。

        Args:
            policy: 调度策略（纯决策，见 interface.py）。
            env: 部署环境（来自 config loader，静态，运行时不变）。
            perf_model: 性能模型（可插拔，默认最简解析式）。框架差异封装在此。
            seed: 随机种子，保证确定性可复现。

        运行态（可变）在事件 handler 中演化，``snapshot()`` 只做投影。
        """
        self.policy = policy
        self.env = env
        self.perf: PerformanceModel = perf_model or AnalyticPerformanceModel()
        self.now: Timestamp = 0.0
        self.queue = EventQueue()
        self.rng = random.Random(seed)

        # 静态环境（来自 config loader，运行时不变）
        self.workers: dict[str, Worker] = {w.worker_id: w for w in env.workers}
        self.links: list[Link] = list(env.links)

        # 动态运行态：为每个静态 worker 初始化一个 WorkerState
        self.worker_state: dict[str, WorkerState] = {
            wid: WorkerState() for wid in self.workers
        }
        self.cache_entries: dict[tuple[str, str], CacheObservation] = {}

        # Week 2 再填充：self.requests / self.reservations / self.transfers /
        # self.metrics。RequestState 与 Metrics 类型届时随生命周期/指标一起定义。
        self.requests = {}
        self.reservations = {}
        self.transfers = {}
        self.metrics = Metrics()

    def schedule(
        self,
        delay: Timestamp,
        kind: EventKind,
        request_id: Optional[str] = None,
        payload: Any = None,
    ) -> None:
        """在 ``self.now + delay`` 插入一个事件（delay 为相对时间）。"""
        self.queue.push(self.now + delay, kind, request_id, payload)
        # raise NotImplementedError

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

    def _dispatch(self, event: Event) -> None:
        handler = {
            EventKind.REQUEST_ARRIVAL: self._on_request_arrival,
            EventKind.PREFILL_COMPLETE: self._on_prefill_complete,
            EventKind.TRANSFER_COMPLETE: self._on_transfer_complete,
            EventKind.DECODE_COMPLETE: self._on_decode_complete,
            EventKind.LEASE_EXPIRY: self._on_lease_expiry,
        }.get(event.kind)
        if handler is None:
            raise ValueError(f"Unknown event kind: {event.kind}")
        handler(event)

    # ---- 事件 handlers：每个负责一次状态迁移，Week 2 再补全 transfer/lease ----

    def _on_request_arrival(self, event: Event) -> None:
        """新请求到达。

        流程：从 ``event.payload`` 取 Request → 调 ``self.policy.schedule(request,
        self.snapshot())`` → 若返回 ExecutionPlan 则推进到 prefill 并调度
        ``PREFILL_COMPLETE``；若返回 Rejection 则记录并终止该请求。
        """
        request = event.payload
        # 注册运行态：后续事件统一用 request_id 从 self.requests 查询
        self.requests[request.request_id] = RequestState(
            request=request, arrival_time=self.now
        )
        result = self.policy.schedule(request, self.snapshot())
        if isinstance(result, ExecutionPlan):
            # 推进到 prefill 并调度 PREFILL_COMPLETE
            req_state = self.requests[request.request_id]
            req_state.state = LifecycleState.PREFILLING
            req_state.prefill_worker_id = result.prefill_worker_id
            req_state.decode_worker_id = result.decode_worker_id
            req_state.prefill_start = self.now
            prefill_time = self.perf.prefill_seconds(
                request, self.workers[result.prefill_worker_id], self.env
            )
            self.schedule(
                delay=prefill_time,
                kind=EventKind.PREFILL_COMPLETE,
                request_id=request.request_id,
            )
        elif isinstance(result, Rejection):
            # 记录拒绝并终止请求
            self._record_rejection(request, result)
        else:
            raise ValueError(f"Unknown scheduling result: {result}")

    def _on_prefill_complete(self, event: Event) -> None:
        """prefill 完成。

        Week 1 简化版：直接调度 decode（跳过 KV 传输）。
        Week 2 改为：调度 ``TRANSFER_COMPLETE``，模拟 P→D KV 传输时延。
        """
        req_state = self.requests[event.request_id]
        req_state.prefill_end = self.now
        req_state.decode_start = self.now
        req_state.state = LifecycleState.DECODING  # TODO: 2.x 添加传输成本
        decode_time = self.perf.decode_seconds(
            req_state.request, self.workers[req_state.decode_worker_id], self.env
        )
        self.schedule(
            delay=decode_time,
            kind=EventKind.DECODE_COMPLETE,
            request_id=event.request_id
        )

    def _on_transfer_complete(self, event: Event) -> None:
        """KV 传输完成（Week 2）：提交 reservation，进入 decode-ready。"""
        raise NotImplementedError

    def _on_decode_complete(self, event: Event) -> None:
        """decode 完成：请求进入 terminal，释放资源，记录 TTFT/TPOT 指标。"""
        req_state = self.requests[event.request_id]
        req_state.state = LifecycleState.TERMINAL
        req_state.decode_end = self.now
        # 记录 TTFT/TPOT 指标
        self._record_completion(req_state)
        # TODO: 2.x 释放 decode 资源
        # raise NotImplementedError

    def _on_lease_expiry(self, event: Event) -> None:
        """租约过期（Week 2）：回收过期 reservation，释放 KV 容量。"""
        raise NotImplementedError

    def _record_rejection(self, request: Request, rejection: Rejection) -> None:
        """记录拒绝请求的指标。"""
        req_state = self.requests[request.request_id]
        self.metrics.completions.append(
            CompletionRecord(
                request_id=request.request_id,
                outcome="rejected",
                reject_reason=rejection.reason,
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
