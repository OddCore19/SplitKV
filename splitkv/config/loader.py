"""配置加载器：把集群描述 YAML + 设备预设合并成 :class:`Environment`。

分层设计（对应 PRD "Workload and arrival stream" 之外的配置维度）：

- **设备目录**（``presets/devices/*.yaml``）：描述"一张卡能跑多快"（算力/显存），
  与集群无关，随仓库分发；
- **集群描述**（用户自己的 YAML）：描述"部署了几张卡、怎么连"，通过
  ``device:`` 字段引用设备预设。

两者正交、独立演化；loader 在运行时把它们合并成一个不可变 Environment。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..core.domain import Link, Worker, WorkerRole
from ..core.environment import CacheConfig, DeviceSpec, Environment

# 随仓库分发的设备预设目录（相对本文件定位，不依赖当前工作目录）
_PRESETS_DIR = Path(__file__).resolve().parent / "presets" / "devices"


def load_environment(path: str | Path) -> Environment:
    """读取集群描述 YAML，解析其引用的设备预设，组装 Environment。

    Args:
        path: 集群描述 YAML 文件路径。

    Returns:
        不可变的 Environment，其中 workers/links 可直接喂给 Simulator。
    """
    raw = _read_yaml(path)
    workers_raw = raw.get("workers", [])
    devices = _load_devices(workers_raw)
    workers = tuple(_build_worker(w) for w in workers_raw)
    links = tuple(_build_link(l) for l in raw.get("topology", []))
    cache_config = _build_cache(raw.get("cache_tiers", {}))
    return Environment(
        workers=workers,
        links=links,
        devices=devices,
        cache_config=cache_config,
    )


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_devices(workers_raw: list[dict[str, Any]]) -> dict[str, DeviceSpec]:
    """收集 worker 引用的所有设备名，从预设目录解析出 DeviceSpec。"""
    names = {w["device"] for w in workers_raw}
    return {name: _load_device_preset(name) for name in names}


def _load_device_preset(name: str) -> DeviceSpec:
    preset_path = _PRESETS_DIR / f"{name}.yaml"
    if not preset_path.exists():
        raise FileNotFoundError(f"未找到设备预设: {preset_path}")
    raw = _read_yaml(preset_path)
    return DeviceSpec(
        name=raw["name"],
        prefill_tokens_per_s=raw["prefill_tokens_per_s"],
        decode_tokens_per_s=raw["decode_tokens_per_s"],
        hbm_gb=raw["hbm_gb"],
    )


def _build_worker(w: dict[str, Any]) -> Worker:
    return Worker(
        worker_id=w["id"],
        role=WorkerRole(w["role"]),
        model=w.get("model", ""),
        node_id=w.get("node", ""),
        rack_id=w.get("rack", ""),
        device=w["device"],
        max_kv_blocks=w.get("max_kv_blocks"),
        max_concurrent=w.get("max_concurrent"),
    )


def _build_link(l: dict[str, Any]) -> Link:
    # YAML 用人类友好的单位（Gbps / us），domain 用规范 SI（bytes/s / s），在此换算
    return Link(
        link_id=l["link_id"],
        src_id=l["src"],
        dst_id=l["dst"],
        bandwidth_bytes_per_s=l["bandwidth_gbps"] * 1e9 / 8,  # Gbps -> bytes/s
        latency_s=l.get("latency_us", 0) * 1e-6,  # us -> s
    )


def _build_cache(c: dict[str, Any]) -> CacheConfig:
    l1 = c.get("l1", {})
    l2 = c.get("l2", {})
    l3 = c.get("l3", {})
    return CacheConfig(
        l1_capacity_blocks=l1.get("capacity_blocks", 0),
        l2_capacity_blocks=l2.get("capacity_blocks", 0),
        l3_capacity_blocks=l3.get("capacity_blocks", 0),
        l1_restore_s=l1.get("restore_s", 0.0),
        l2_restore_s=l2.get("restore_s", 1e-5),
        l3_restore_s=l3.get("restore_s", 1e-3),
    )
