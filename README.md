# SplitKV

**An experimental joint Prefill/Decode scheduler for disaggregated LLM serving.**

SplitKV explores how worker placement, KV-cache readiness, and network links affect a request's path through prefill and decode. It separates deterministic scheduling decisions from execution, so policies can be compared in a simulator before integration with an inference gateway.

## Implemented

- Immutable request, cluster, worker, cache, and execution-plan models.
- Joint P/D pair selection using an analytic phase-cost model, worker health, available decode KV capacity, and link costs.
- Round Robin, Power of Two, Least Queue, and Cache Aware baseline policies.
- A deterministic discrete-event simulator with decode reservations, cancellation, timeouts, retry generations, lease expiry, worker-failure injection, and lifecycle invariants.
- Tiered cache observations, exact reusable-prefix accounting, cache readiness, and decision breakdowns for accepted and rejected requests.
- YAML cluster configuration and illustrative device presets.

## Scheduling contract

```text
schedule(Request, ClusterSnapshot) -> ExecutionPlan | Rejection
```

A scheduling decision does not issue network calls, read the wall clock, or mutate cluster state. Execution and resource lifecycle management happen separately in the simulator.

## Run the tests

Python 3.10 or newer; no GPU required:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The current suite contains 53 tests covering policies, configuration, cache behavior, reservations, lifecycle cleanup, failure handling, and simulation.

## Code map

| Directory | Purpose |
| --- | --- |
| `splitkv/core/` | Domain models, scheduling protocol, cache and performance models |
| `splitkv/policies/` | Joint placement and comparison baselines |
| `splitkv/sim/` | Event queue, simulator, reservations, and request lifecycle |
| `splitkv/config/` | YAML loading, example cluster, and device presets |
| `splitkv/adapter/` | Reserved for future adapters; not implemented |
| `tests/` | CPU-only behavioral and invariant checks |

## Status and limits

This is a **simulation-first research prototype**, not a deployed SGLang integration. The SGLang Model Gateway adapter is not implemented. Device-rate presets are illustrative estimates, not measured GPU profiles. Cache readiness and reuse are modeled; a full fetch-versus-recompute cost optimizer and multi-hop route optimization remain future work.

No production throughput, latency improvement, or large-cluster deployment result is claimed. The project does not replace SGLang's engine scheduler, prefix cache, or KV-transfer transport.
