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
