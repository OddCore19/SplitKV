"""Adapter 包（Week 5+，尚未实现）。

- **Simulator Adapter**：内存内实现 worker/cache/link/事件完成，配 seeded
  事件队列。
- **SGLang Adapter**：把 Model Gateway 的 request/worker 状态翻译进调度接口，
  通过既有 PD 路径派发，并导出决策指标。

两者都必须满足与调度核心相同的契约（纯决策、执行分离）。

TODO(week5): 实现 Simulator Adapter 与 SGLang Adapter。
"""
