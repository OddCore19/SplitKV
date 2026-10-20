"""SplitKV 静态环境模型：设备预设与部署环境。

本模块定义配置 loader 的产物——不可变的 :class:`Environment`。它与
``domain.py`` 的分工：

- ``domain.py`` 定义调度器接口的输入/输出类型（``Request``、``ClusterSnapshot``、
  ``ExecutionPlan`` 等）；
- 本模块定义"部署环境是什么"（有哪些 worker、跑在什么设备上、怎么连、缓存容量）。

原则：``Environment`` 只装**静态规格 + 性能参数**，绝不装运行时状态（队列长度、
在途字节、缓存命中等由 Simulator 演化）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .domain import Link, Worker


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    """一张 GPU 设备的性能预设（静态，来自 ``config/presets/devices/``）。

    Week 1 用粗粒度标量速率；后续可按 dtype / batch / seq 长度细化成表。
    """

    name: str  # 设备名，如 "h100"、"b300"
    prefill_tokens_per_s: float  # 标量 prefill 速率（后续可细分）
    decode_tokens_per_s: float  # 标量 decode 速率
    hbm_gb: float  # 显存容量


@dataclass(frozen=True, slots=True)
class CacheConfig:
    """三级缓存的静态容量与 restore 时延（Week 3 使用）。

    ``restore_s`` 表示从该级恢复/预取到可用所需的时延；L1 通常为 0（已在 GPU）。
    """

    l1_capacity_blocks: int = 0  # GPU 显存内
    l2_capacity_blocks: int = 0  # CPU 内存内
    l3_capacity_blocks: int = 0  # 外部存储
    l1_restore_s: float = 0.0
    l2_restore_s: float = 1e-5  # 10 us
    l3_restore_s: float = 1e-3  # 1 ms


@dataclass(frozen=True, slots=True)
class Environment:
    """部署环境的不可变描述（config loader 的产物）。

    - ``workers`` / ``links``：静态清单与拓扑，直接喂给 Simulator；
    - ``devices``：设备名 -> ``DeviceSpec``，供性能模型按 ``Worker.device`` 查速率；
    - ``cache_config``：三级缓存容量，Week 3 才用。
    """

    workers: tuple[Worker, ...]
    links: tuple[Link, ...]
    devices: Mapping[str, DeviceSpec]  # 设备名 -> 设备预设
    cache_config: CacheConfig = CacheConfig()
