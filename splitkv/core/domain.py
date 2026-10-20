"""SplitKV 领域模型（domain model）。

本模块定义调度器唯一外部接口所依赖的不可变数据类型。所有类型均为
``frozen`` dataclass，构造后不可修改，从而让调度决策可以被确定性复现
（契约详见 ``interface.py``）。

设计原则：

- **不可变**：所有字段 ``frozen=True, slots=True``，禁止在调度过程中原地修改。
- **时间注入**：时间一律用 ``Timestamp``（单位：秒）从外部注入，绝不读取
  wall clock，保证模拟可复现。
- **枚举离散状态**：用 ``Enum`` 表达角色、健康、缓存层级等，避免字符串魔法值。
- **未知即缺失**：遥测字段用 ``Optional`` 表示"未上报/未知"，调度时按保守
  估计处理（见 PRD "Telemetry" 一节）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# 模拟/观测时间戳，单位：秒。由事件循环或 Adapter 注入，不读系统时钟。
Timestamp = float


class WorkerRole(str, Enum):
    """worker 在 P/D 分离架构中的角色。"""

    PREFILL = "prefill"
    DECODE = "decode"


class HealthStatus(str, Enum):
    """worker 健康状态。未知表示未上报或上报过期，按保守处理。"""

    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class CacheTier(str, Enum):
    """HiCache 多级缓存层级（见 PRD "Cache model"）。"""

    L1_GPU = "l1_gpu"  # GPU 显存内
    L2_CPU = "l2_cpu"  # CPU 内存内
    L3_EXTERNAL = "l3_external"  # 外部存储（如 NVMe/网络盘）


class CacheReadiness(str, Enum):
    """缓存条目的就绪状态。

    用于区分"立即可用的 GPU 命中"与"正在 prefetch 的 L3 条目"，避免把
    prefetch 中的条目当成即时可用（见 User Story #8）。
    """

    RESIDENT = "resident"  # 已驻留，立即可用
    PREFETCHING = "prefetching"  # 正在加载，尚未可用
    EVICTING = "evicting"  # 正在淘汰，即将失效
    UNKNOWN = "unknown"  # 未知，按保守估计


class ReuseAction(str, Enum):
    """缓存复用动作（见 PRD "Solution" 与 User Story #9）。"""

    REUSE = "reuse"  # 直接复用已驻留前缀
    PREFETCH = "prefetch"  # 从远端/低层级恢复前缀
    RECOMPUTE = "recompute"  # 忽略远端缓存，用本地较短前缀重算 suffix


class RejectionReason(str, Enum):
    """类型化拒绝原因（见 PRD "Scheduling objective" 候选过滤）。"""

    NO_FEASIBLE_PAIR = "no_feasible_pair"
    UNHEALTHY_WORKER = "unhealthy_worker"
    INCOMPATIBLE_MODEL = "incompatible_model"
    OVER_CAPACITY = "over_capacity"
    CIRCUIT_BREAKER_OPEN = "circuit_breaker_open"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    POLICY_CONSTRAINT = "policy_constraint"
    NO_LINK = "no_link"  # P→D 无可用传输链路（2.6）


class LifecycleState(str, Enum):
    """请求生命周期状态（见 PRD "Reservation and lifecycle semantics"）。

    ``PREFILLING`` 同时涵盖 PRD 中的 "restoring or prefilling"；cancellation
    与 failure 从任意非终态均可发生，不单独设状态。
    """

    QUEUED = "queued"
    DECODE_RESERVED = "decode_reserved"
    CACHE_LOOKUP = "cache_lookup"
    PREFILLING = "prefilling"
    TRANSFERRING = "transferring"
    DECODE_READY = "decode_ready"
    DECODING = "decoding"
    TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class Request:
    """一条待调度请求的不可变描述。

    ``request_id`` 在整个逻辑生命周期内保持稳定，重试时不变；代际信息由
    ``Reservation.generation`` 表达，而非体现在本类型中。
    """

    request_id: str
    prompt_length: int  # 总 prompt token 数
    prefix_ids: tuple[str, ...]  # 有序的稳定前缀标识（token-block hash），用于缓存匹配
    estimated_output_length: int  # 预估输出 token 数
    priority: int = 0  # 数值越大优先级越高
    tenant: str = "default"  # 租户标识，用于公平性目标
    ttft_slo: Optional[float] = None  # TTFT 目标（秒），None 表示无硬目标
    tpot_slo: Optional[float] = None  # TPOT 目标（秒），None 表示无硬目标


@dataclass(frozen=True, slots=True)
class Worker:
    """worker 的静态身份与能力描述（不随负载变化）。

    动态负载与健康状态见 :class:`WorkerReport`，两者通过 ``worker_id`` 关联。
    容量字段按角色取用：decode 用 ``max_kv_blocks``，prefill 用 ``max_concurrent``。
    ``device`` 是设备预设名，指向 ``DeviceSpec``（算力/显存参数），供性能模型查询。
    """

    worker_id: str
    role: WorkerRole
    model: str  # 模型标识，用于兼容性校验
    node_id: str  # 所在节点，用于拓扑/机架定位
    rack_id: str  # 所在机架，用于跨机架惩罚
    device: str  # 设备预设名，如 "h100"、"b300"
    max_kv_blocks: Optional[int] = None  # decode 角色下的 KV block 总量
    max_concurrent: Optional[int] = None  # prefill 角色下的并发上限


@dataclass(frozen=True, slots=True)
class WorkerReport:
    """worker 的周期性动态遥测快照（非逐请求同步查询）。

    对应 PRD "Worker and cache telemetry" 中的 worker report。缺失字段以
    ``None``/``0`` 表示未知，消费者需做保守 fallback。
    """

    worker_id: str
    health: HealthStatus = HealthStatus.UNKNOWN
    active_requests: int = 0  # 当前活跃请求数
    queued_prompt_tokens: int = 0  # 排队中的 prompt token 总量
    prefill_tokens_per_s: Optional[float] = None  # 近期 prefill 速率
    decode_tokens_per_s: Optional[float] = None  # 近期 decode 速率
    free_kv_blocks: Optional[int] = None  # 空闲 KV block 数
    transfer_queue_depth: int = 0  # KV 传输队列深度
    observed_at: Timestamp = 0.0  # 快照观测时间


@dataclass(frozen=True, slots=True)
class CacheObservation:
    """某 worker 缓存中某个前缀条目的观测快照。

    携带 tier/readiness/generation/timestamp，使调度能区分不同层级与就绪状态。
    ``token_length`` 是**该驻留条目覆盖的 token 数**（固有属性）；"对某个请求
    能复用多少 token"是匹配结果，由 ``core.cache.reusable_tokens()`` 计算，不存
    在这里。
    """

    worker_id: str
    prefix_id: str  # 紧凑前缀标识（token-block hash）
    token_length: int  # 该条目覆盖的 token 数
    tier: CacheTier
    readiness: CacheReadiness = CacheReadiness.UNKNOWN
    size_bytes: int = 0  # 条目字节大小
    generation: int = 0  # 观测版本，用于识别过期信息
    observed_at: Timestamp = 0.0  # 观测时间


@dataclass(frozen=True, slots=True)
class Link:
    """节点/worker 之间的有向传输链路。

    ``in_flight_bytes`` 表示当前在途传输字节数，用于估计带宽争用
    （对应 PRD "link contention"）。
    """

    link_id: str
    src_id: str  # 源端点 id（节点或 worker）
    dst_id: str  # 目的端点 id
    bandwidth_bytes_per_s: float  # 有效带宽
    latency_s: float = 0.0  # 固定握手/传播时延
    in_flight_bytes: int = 0  # 在途字节，用于争用估计


@dataclass(frozen=True, slots=True)
class TransferRoute:
    """KV 传输路径。``hops`` 为有序端点 id，``links`` 为对应链路 id。"""

    hops: tuple[str, ...] = ()
    links: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PhaseCostEstimate:
    """单个候选 P/D pair 的分阶段成本估计。

    单位统一为秒，除 ``decode_service_risk_s``（归一化风险）外。对应 PRD
    "Scheduling objective" 中的各估计项。
    """

    prefill_queue_s: float = 0.0  # Prefill 排队延迟
    cache_readiness_s: float = 0.0  # 缓存就绪等待（如 prefetch 未完成）
    prefill_compute_s: float = 0.0  # 剩余 Prefill 计算
    kv_transfer_s: float = 0.0  # KV 传输时间
    decode_queue_s: float = 0.0  # Decode 排队延迟
    decode_service_risk_s: float = 0.0  # Decode 服务风险（归一化，非严格时长）

    @property
    def total_s(self) -> float:
        """延时类分项之和（不含风险分项）。"""
        return (
            self.prefill_queue_s
            + self.cache_readiness_s
            + self.prefill_compute_s
            + self.kv_transfer_s
            + self.decode_queue_s
        )


@dataclass(frozen=True, slots=True)
class Reservation:
    """decode 端 KV 容量的逻辑预留。

    在昂贵的 prefill 开始前先 reserve decode 容量，避免 prefill 完成后因
    decode 无可用容量产生 orphan work。``generation`` 区分重试代际，
    ``lease_expires_at`` 支持过期回收（见 User Story #4、#17、PRD lifecycle）。
    """

    request_id: str
    generation: int  # 尝试代际，重试递增
    decode_worker_id: str  # 预留到的 decode worker
    kv_blocks: int  # 预估 KV block 数
    lease_expires_at: Timestamp  # 租约过期时间，过期可回收


@dataclass(frozen=True, slots=True)
class DecisionBreakdown:
    """决策的可解释记录（见 User Story #13、PRD "Observability"）。

    每次 accept/reject 都应包含：可行候选数、被拒原因列表、人类可读理由。
    """

    feasible_candidates: int = 0
    rejected_reasons: tuple[RejectionReason, ...] = ()
    reason: str = ""  # 人类可读的决策理由


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """调度器返回的完整执行计划（见 PRD "Primary seam"）。

    包含选定的 P/D pair、缓存复用方案、分阶段成本、资源预留、传输路由与
    决策解释。调度阶段只返回本结构，实际执行由调用方在接受 plan 后进行。
    """

    prefill_worker_id: str
    decode_worker_id: str
    reuse_action: ReuseAction
    reusable_tokens: int = 0  # 实际可复用的前缀 token 数
    prefix_source_worker_id: Optional[str] = None  # 缓存来源 worker；recompute 时为 None
    phase_costs: PhaseCostEstimate = field(default_factory=PhaseCostEstimate)
    reservation: Optional[Reservation] = None
    transfer_route: Optional[TransferRoute] = None
    breakdown: DecisionBreakdown = field(default_factory=DecisionBreakdown)


@dataclass(frozen=True, slots=True)
class Rejection:
    """带类型的拒绝结果（见 PRD "Primary seam"）。

    ``breakdown`` 携带可解释信息（可行候选数、被拒原因、人类可读理由），
    与 ``ExecutionPlan.breakdown`` 对称——拒绝也是一次决策（2.6）。
    """

    reason: RejectionReason
    detail: str = ""  # 补充说明，便于诊断
    breakdown: DecisionBreakdown = field(default_factory=DecisionBreakdown)


@dataclass(frozen=True, slots=True)
class ClusterSnapshot:
    """调度决策时点的集群不可变快照（见 PRD "Primary seam"）。

    汇总可用 worker、动态遥测、缓存观测、链路拓扑与快照时间。所有内容均为
    该时点的观测值，调度器不得假设快照之外的状态。
    """

    workers: tuple[Worker, ...] = ()  # 静态 worker 清单
    reports: tuple[WorkerReport, ...] = ()  # 动态遥测快照
    cache: tuple[CacheObservation, ...] = ()  # 缓存观测
    links: tuple[Link, ...] = ()  # 链路拓扑
    observed_at: Timestamp = 0.0  # 快照时间
