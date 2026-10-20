"""生命周期状态机测试（Week 2 / 2.3）。

验证完整状态路径（含 transfer 阶段）、传输插入的时延，以及终态清理。
"""

from __future__ import annotations

from splitkv.core.domain import LifecycleState, Request
from splitkv.core.performance import AnalyticPerformanceModel
from splitkv.policies.joint import JointPD
from splitkv.sim.event_loop import EventKind, Simulator


def _sim(env):
    return Simulator(JointPD(AnalyticPerformanceModel(), env), env, seed=1)


def _arrive(sim, request, t=0.0):
    sim.queue.push(t, EventKind.REQUEST_ARRIVAL, request.request_id, request)


def test_full_state_path_includes_transfer(env):
    sim = _sim(env)
    # h100 prefill 4000 tok/s → prompt 4000 时 prefill_time = 1.0s
    _arrive(sim, Request("r", 4000, (), 40))

    sim.run(until=0.0)
    assert sim.requests["r"].state is LifecycleState.PREFILLING

    sim.run(until=1.0)
    assert sim.requests["r"].state is LifecycleState.TRANSFERRING

    sim.run(until=1e6)
    assert sim.requests["r"].state is LifecycleState.TERMINAL


def test_transfer_inserts_gap_between_prefill_and_decode(env):
    sim = _sim(env)
    _arrive(sim, Request("r", 4000, (), 40))
    sim.run(until=1e6)

    st = sim.requests["r"]
    assert st.prefill_end is not None
    assert st.decode_start is not None
    assert st.decode_start > st.prefill_end  # 传输阶段产生正的时间间隔


def test_all_requests_end_terminal_and_no_leak(env):
    sim = _sim(env)
    for i in range(6):
        _arrive(sim, Request(f"r{i}", 1000, (), 20), t=float(i))
    sim.run(until=1e6)

    assert all(st.state is LifecycleState.TERMINAL for st in sim.requests.values())
    assert sim.reservations == {}
