"""成本模型（Week 1 / 1.6，尚未实现）。

职责：给定候选 P/D pair 与快照，估计 :class:`PhaseCostEstimate` 各分项：

- prefill queue delay（排队 token / 近期 prefill 速率）
- cache readiness delay（依据 tier 与 readiness）
- 剩余 prefill compute（未命中 token 数）
- KV transfer time（字节 / 有效带宽 + 固定握手 + 在途争用）
- decode queue delay 与 decode service risk

计划：先用常数/线性占位，随后用真实小模型 profile 校准；每个估计都要可
暴露、可对比预测值与观测值（见 PRD "Primary risks" 第 4 条）。

TODO(week1.6): 实现 PhaseCostEstimate 的估计函数。
"""
