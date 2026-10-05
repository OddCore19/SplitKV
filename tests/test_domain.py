"""领域模型测试（1.6c）。

覆盖不可变性与派生计算。TODO(你补充)：更多 enum/默认值边界。
"""

from __future__ import annotations

import dataclasses

import pytest

from splitkv.core.domain import PhaseCostEstimate, Request


def test_request_is_frozen():
    r = Request("r", 1, (), 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.prompt_length = 2  # type: ignore[misc]


def test_phase_cost_total_sums_delay_terms():
    c = PhaseCostEstimate(
        prefill_queue_s=1.0,
        cache_readiness_s=0.5,
        prefill_compute_s=2.0,
        kv_transfer_s=3.0,
        decode_queue_s=4.0,
        decode_service_risk_s=99.0,
    )
    # total_s 只累加延时项，不含 risk
    assert c.total_s == pytest.approx(10.5)
