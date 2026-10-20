"""缓存前缀匹配（纯函数，Week 3 / 3.2）。

在"缓存驻留条目"（:class:`CacheObservation`，描述某 worker 上某个 block 覆盖
多少 token）与"某个请求能复用多少 token"之间做匹配。策略与性能模型都调用这里，
不自行解释缓存字段。
"""

from __future__ import annotations

from typing import Mapping

from .domain import CacheObservation, CacheReadiness, CacheTier, Request


def _matched_prefix(
    request: Request, observations: tuple[CacheObservation, ...]
) -> list[CacheObservation]:
    """按 ``request.prefix_ids`` 的顺序做最长 **leading** 匹配。

    遇到第一个未驻留/失效条目即停止（前缀复用必须是连续的）。返回命中的条目
    序列（可能覆盖超过 prompt_length，由调用方裁剪）。
    """
    by_id = {o.prefix_id: o for o in observations}
    matched: list[CacheObservation] = []
    remaining = request.prompt_length
    for prefix_id in request.prefix_ids:
        if remaining <= 0:
            break
        obs = by_id.get(prefix_id)
        if obs is None or obs.readiness in (
            CacheReadiness.EVICTING,
            CacheReadiness.UNKNOWN,
        ):
            break
        matched.append(obs)
        remaining -= obs.token_length
    return matched


def reusable_tokens(
    request: Request, observations: tuple[CacheObservation, ...]
) -> int:
    """返回 request 前缀在给定观测集合（通常属于同一 worker）中可复用的 token 数。

    精确、有序、连续前缀匹配；无命中返回 0。
    """
    remaining = request.prompt_length
    total = 0
    for obs in _matched_prefix(request, observations):
        take = min(obs.token_length, remaining)
        total += take
        remaining -= take
        if remaining <= 0:
            break
    return total


def cache_readiness_seconds(
    request: Request,
    observations: tuple[CacheObservation, ...],
    restore_s: Mapping[CacheTier, float],
) -> float:
    """返回复用匹配前缀所需的 prefetch 等待（命中条目中最大的 restore 时延）。

    L1 且非 PREFETCHING 的条目视为即时（0 时延）；L2/L3 或 PREFETCHING 走
    ``restore_s`` 对应时延。
    """
    matched = _matched_prefix(request, observations)
    delays = [
        restore_s.get(obs.tier, 0.0)
        for obs in matched
        if obs.tier is not CacheTier.L1_GPU
        or obs.readiness is CacheReadiness.PREFETCHING
    ]
    return max(delays, default=0.0)
