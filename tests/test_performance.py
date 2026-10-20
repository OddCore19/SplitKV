"""性能模型测试（1.6c）。

覆盖 AnalyticPerformanceModel 的线性关系与设备速率来源。
"""

from __future__ import annotations

import pytest

from splitkv.core.domain import Request, WorkerRole
from splitkv.core.performance import AnalyticPerformanceModel


def _prefill_worker(env):
    return next(w for w in env.workers if w.role is WorkerRole.PREFILL)


def _decode_worker(env):
    return next(w for w in env.workers if w.role is WorkerRole.DECODE)


def test_prefill_seconds_linear_in_prompt(env):
    model = AnalyticPerformanceModel()
    w = _prefill_worker(env)
    rate = env.devices[w.device].prefill_tokens_per_s
    assert model.prefill_seconds(Request("a", 1000, (), 10), w, env) == pytest.approx(1000 / rate)
    assert model.prefill_seconds(Request("b", 2000, (), 10), w, env) == pytest.approx(2 * (1000 / rate))


def test_decode_seconds_linear_in_output(env):
    model = AnalyticPerformanceModel()
    w = _decode_worker(env)
    rate = env.devices[w.device].decode_tokens_per_s
    assert model.decode_seconds(Request("a", 10, (), 40), w, env) == pytest.approx(40 / rate)
    assert model.decode_seconds(Request("b", 10, (), 80), w, env) == pytest.approx(2 * (40 / rate))


def test_tpot_equals_inverse_decode_rate(env):
    """TPOT = decode_s / output_tokens 应等于 1/decode_rate。"""
    model = AnalyticPerformanceModel()
    w = _decode_worker(env)
    out = 50
    decode_s = model.decode_seconds(Request("a", 10, (), out), w, env)
    assert decode_s / out == pytest.approx(1 / env.devices[w.device].decode_tokens_per_s)


def test_transfer_seconds_matches_phase_costs(env, snapshot):
    """transfer_seconds 是 phase_costs 中 kv_transfer_s 的单一来源。"""
    model = AnalyticPerformanceModel()
    p = _prefill_worker(env)
    d = _decode_worker(env)
    link = next(
        l for l in env.links if l.src_id == p.worker_id and l.dst_id == d.worker_id
    )
    req = Request("a", 4000, (), 40)
    direct = model.transfer_seconds(req, p, d, link, env)
    costs = model.phase_costs(req, p, d, link, snapshot, env)
    assert costs.kv_transfer_s == pytest.approx(direct)
