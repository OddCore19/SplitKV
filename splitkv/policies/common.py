"""策略共用 helper（baselines 与 joint 共享，避免重复实现）。"""

from __future__ import annotations

from typing import Optional

from ..core.domain import ClusterSnapshot, Link, Worker, WorkerReport, WorkerRole


def workers_of_role(snapshot: ClusterSnapshot, role: WorkerRole) -> list[Worker]:
    """从快照过滤出指定角色的静态 worker（保序）。"""
    return [w for w in snapshot.workers if w.role is role]


def report_index(snapshot: ClusterSnapshot) -> dict[str, WorkerReport]:
    """把 reports 一次性转成 ``{worker_id: WorkerReport}``，供 O(1) 查询。

    不要在每个 min/max 的 key 函数里做 O(N) 线性扫描（那会变成 O(N^2)）。
    """
    return {r.worker_id: r for r in snapshot.reports}


def find_link(snapshot: ClusterSnapshot, src_id: str, dst_id: str) -> Optional[Link]:
    """查找 ``src_id -> dst_id`` 的有向链路；无则返回 None。

    调用方（如联合选择）应把"无链路"当作该 pair 不可行。
    """
    for link in snapshot.links:
        if link.src_id == src_id and link.dst_id == dst_id:
            return link
    return None
