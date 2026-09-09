"""缓存复用匹配（纯函数）。

本模块提供"给定请求与缓存观测，算出可复用前缀长度"的纯函数。它是
"近似缓存感知"（Week 1）与未来"精确缓存感知"（Week 3）的共同入口：

- **Week 1 近似**：读 ``CacheObservation.reusable_tokens`` 的最大值；
- **Week 3 精确**：按 ``Request.prefix_ids`` 做最长前缀匹配，并把
  ``reusable_tokens`` 从 ``CacheObservation`` 挪出（它本质是匹配结果，
  不是驻留观测的固有属性）。

策略只调用这里的函数、不关心实现，因此 Week 3 的改动不触碰策略层
（见 PRD "Cache model" 与 "Primary seam"）。
"""

from __future__ import annotations

from .domain import CacheObservation, Request


def reusable_tokens(
    request: Request, observations: tuple[CacheObservation, ...]
) -> int:
    """返回 request 前缀在给定观测集合（通常属于同一 worker）中可复用的 token 数。

    Args:
        request: 待匹配的请求，携带 ``prefix_ids``（有序 token-block hash）。
        observations: 某个 worker 的缓存观测集合。

    Returns:
        可复用的头部 token 数；无任何命中时返回 0。

    Week 1 近似实现（占位，待实现）：
        取 observations 中 ``reusable_tokens`` 字段的最大值；无观测或字段
        均为 None 时返回 0。

    Week 3 精确实现（替换上面的近似）：
        按 request.prefix_ids 的顺序，与 observations 中驻留的 block 做最长
        前缀匹配，累加匹配到的 token 数。届时 CacheObservation 需要表达
        "驻留 block 覆盖多少 token"（``reusable_tokens`` 从驻留观测中移除，
        改为匹配函数的返回值）。
    """
    raise NotImplementedError
