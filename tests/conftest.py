"""共享 fixtures。

运行方式（在项目根目录 `splitkv/` 下）::

    /opt/anaconda3/bin/python -m pytest

用 ``python -m pytest``（而非裸 ``pytest``）可确保项目根目录在 ``sys.path`` 上，
从而 ``import splitkv`` 成功。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from splitkv.config import load_environment
from splitkv.core.domain import (
    CacheObservation,
    CacheTier,
    ClusterSnapshot,
    Request,
    WorkerReport,
)

CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "splitkv" / "config" / "example_cluster.yaml"
)


@pytest.fixture
def env():
    """加载示例集群配置得到的 Environment。"""
    return load_environment(CONFIG_PATH)


@pytest.fixture
def sample_request() -> Request:
    """一条普通请求（512 prompt / 64 output）。"""
    return Request(
        request_id="req-test",
        prompt_length=512,
        prefix_ids=("blk0", "blk1"),
        estimated_output_length=64,
    )


@pytest.fixture
def snapshot(env) -> ClusterSnapshot:
    """均匀负载快照 + 一条挂在 decode worker 上的高 reusable 缓存观测。

    那条 decode 观测用于验证 CacheAware 会按角色过滤。
    """
    reports = tuple(
        WorkerReport(
            worker_id=w.worker_id,
            queued_prompt_tokens=100,
            free_kv_blocks=1000,
        )
        for w in env.workers
    )
    cache = (
        CacheObservation(
            worker_id="p0", prefix_id="blk1", reusable_tokens=100, tier=CacheTier.L1_GPU
        ),
        CacheObservation(
            worker_id="d0", prefix_id="blk1", reusable_tokens=999, tier=CacheTier.L1_GPU
        ),
    )
    return ClusterSnapshot(
        workers=env.workers,
        reports=reports,
        cache=cache,
        links=env.links,
        observed_at=1.0,
    )
