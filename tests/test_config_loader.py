"""配置加载测试（1.6c）。

覆盖 YAML → Environment 的解析、单位换算与错误处理。
"""

from __future__ import annotations

import pytest

from splitkv.config import load_environment
from splitkv.core.domain import WorkerRole


def test_loads_all_workers(env):
    assert len(env.workers) == 4
    assert {w.role for w in env.workers} == {WorkerRole.PREFILL, WorkerRole.DECODE}
    assert all(w.device for w in env.workers)


def test_topology_unit_conversion(env):
    assert len(env.links) == 4
    link = next(l for l in env.links if l.link_id == "p0-d0")
    assert link.bandwidth_bytes_per_s == pytest.approx(400e9 / 8)  # 400 Gbps -> bytes/s
    assert link.latency_s == pytest.approx(1e-6)  # 1 us -> s


def test_devices_resolved_from_workers(env):
    assert set(env.devices) == {w.device for w in env.workers}
    assert env.devices["h100"].prefill_tokens_per_s == 4000
    assert env.devices["h100"].decode_tokens_per_s == 40


def test_missing_preset_raises(tmp_path):
    bad = tmp_path / "cluster.yaml"
    bad.write_text(
        "workers:\n"
        "  - {id: x, role: prefill, device: nonexistent}\n"
        "topology: []\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        load_environment(bad)
