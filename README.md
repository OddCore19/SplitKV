# SplitKV

面向 SGLang 的拓扑与多级缓存感知 P/D（Prefill/Decode）联合调度器。

详细设计与范围见 `SPLITKV_PRD.md`（同仓库上级目录），执行计划见 [PLAN.md](./PLAN.md)。

## 核心契约

- 唯一外部接口：`schedule(Request, ClusterSnapshot) -> ExecutionPlan | Rejection`
- 纯函数、确定性、无副作用，时间由外部注入
- 调度逻辑与物理集群规模解耦：模拟器与 SGLang Adapter 复用同一套调度核心

## 目录

```
splitkv/core       领域模型 + 调度接口
splitkv/sim        确定性离散事件模拟器
splitkv/policies   策略实现（含实验基线）
splitkv/adapter    Simulator / SGLang Adapter
```

## 快速开始

```bash
uv venv --python=3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest
```
