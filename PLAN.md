# SplitKV 项目计划（PLAN）

> 与 `SPLITKV_PRD.md` 配套的执行计划。PRD 定义"做什么"，本文件定义"按什么顺序做、做到什么程度算完成"。
>
> 状态标记：`[x]` 已完成 / `[ ]` 待做。

## 1. 目标与时间线

| 周 | 里程碑 | 一句话目标 | 状态 |
| --- | --- | --- | --- |
| 1 | Foundation | 领域模型 + 调度接口 + 确定性事件循环 + 基线策略 | 进行中 |
| 2 | PD correctness | 联合 P/D pair、Decode reservation、生命周期/取消/超时/重试 | 未开始 |
| 3 | Cache & topology | 三级缓存感知、fetch-vs-recompute、链路争用 | 未开始 |
| 4 | Evaluation | workload 生成器、拓扑场景、基线对比、消融 | 未开始 |
| 5 | SGLang integration | Gateway Adapter、telemetry fallback、fake-backend demo | 未开始 |
| 6 | Portfolio release | 架构/正确性叙事、可复现命令、图表、录屏 demo | 未开始 |

> 说明：周→里程碑的映射采用"一周一个里程碑"的假设（共六周）。如需调整排期，改本表即可。

## 2. 前置决策

| 决策点 | 结论 | 状态 |
| --- | --- | --- |
| 核心语言 | **Python**（模拟器 + 调度核心 + 基线策略） | 已定 |
| Adapter 语言 | Rust 薄层对接 SGLang Model Gateway policy seam | 待 Milestone 5 前确认 |
| GPU 预算 | 仅 Milestone 5 真实集成需要（云 GPU 或远端 Linux） | 待定 |
| 包名 | `splitkv`（源码目录 `splitkv/`，与 package 同名） | 已定 |
| 环境配置格式 | YAML schema（静态规格 + 性能参数，不含运行时状态） | 已定 |
| 性能模型 | `PerformanceModel` 接口，框架差异关进这里（默认解析式实现） | 已定 |
| 框架支持 | 核心框架无关，SGLang/vLLM 通过换 `PerformanceModel` 接入 | 已定 |
| 扩展方向 | 先做 SplitKV，harness 层后续再单独抽出来发展（不现在拆分） | 已定 |

## 3. 目录结构

```
splitkv/
├── PLAN.md                  # 本文件
├── README.md                # 项目简介 + 快速开始
├── pyproject.toml           # 构建/依赖/ruff/mypy/pytest 配置
├── .gitignore
└── splitkv/
    ├── __init__.py
    ├── core/                # 领域模型 + 调度接口（无副作用、确定性）
    │   ├── domain.py        # [x] dataclass 与 enum
    │   ├── interface.py     # [x] SchedulingPolicy 协议
    │   └── performance.py   # [ ] PerformanceModel 接口（现 costs.py 占位，1.6 升级）
    ├── config/              # [ ] 环境配置 schema + YAML loader（静态规格+性能参数）
    │   └── __init__.py
    ├── sim/                 # 确定性离散事件模拟器
    │   ├── __init__.py
    │   └── event_loop.py    # [ ] 事件队列 + 主循环（stub）
    ├── policies/            # 策略实现（均走同一接口）
    │   ├── __init__.py
    │   └── baselines.py     # [ ] Round Robin / Power of Two / Least Queue / Cache Aware（stub）
    └── adapter/             # Simulator Adapter 与 SGLang Adapter（Week 5+）
        └── __init__.py      # [ ]（stub）
```

## 4. 核心契约（先读这段再写代码）

- **唯一外部接口**：`schedule(Request, ClusterSnapshot) -> ExecutionPlan | Rejection`。
- **纯函数**：无网络调用、不读 wall clock、不修改 worker/缓存状态；时间通过 `ClusterSnapshot.observed_at` 注入。
- **确定性**：相同输入（含 seed）必须返回相同 plan，保证模拟可复现。
- **执行与状态变更分离**：调度只返回 plan，状态变更由调用方接受 plan 之后执行。这样 Simulator 与 SGLang Adapter 复用同一套调度逻辑。

### 可插拔架构（四个 seam）

设计原则：**声明式配置进去，可比的指标出来；中间一切都是可插拔的接口。**
"支持不同推理框架"的落点只在性能模型，其余 seam 保持不变。

| seam | 输入 → 输出 | 负责模块 | 状态 |
| --- | --- | --- | --- |
| 环境配置 | YAML 配置 → 静态 `Worker`/`Link`/缓存参数 + 性能参数 | `config/` | 未开始 |
| 性能模型 | 负载 + 放置 + 设备参数 → 各阶段耗时 | `core/performance.py` | 占位（`costs.py`） |
| 策略 | `Request + Snapshot → ExecutionPlan` | `core/interface.py` + `policies/` | 已定 |
| workload trace | trace 文件 → 请求到达流 | `sim/` | 未开始 |

**配置与运行态分离**（关键约束）：

- 配置只描述**静态规格 + 性能参数**：worker 角色、node/rack、链路带宽/时延、
  L1/L2/L3 缓存容量与并发、prefill/decode 速率、KV 传输后端。
- 运行态（队列长度、在途字节、租约、缓存命中）由模拟器演化，**绝不写进配置**，
  否则破坏确定性与可复现性。
- 框架差异（SGLang vs vLLM）封装在 `PerformanceModel` 实现里；核心不引入任何
  SGLang/vLLM 类型。后续抽成独立 harness 时，这四个 seam 就是对外 API。

## 5. 第 1 周：Foundation

**验收目标**：能跑一个最小模拟（均匀拓扑，Round Robin vs Least Queue），输出决策与基本指标；同一 seed 结果逐事件一致。

- [x] **1.1 仓库初始化与选型** — 骨架已建（`pyproject.toml`、`.gitignore`、目录结构、README）。
- [x] **1.2 领域模型** — `core/domain.py`（dataclass + enum，见下）。
- [x] **1.3 调度接口** — `core/interface.py`（`SchedulingPolicy` 协议 + 契约文档）。
- [x] **1.4 确定性事件循环** — `sim/event_loop.py`：`heapq` 事件队列、seeded RNG、事件类型（request arrival / prefill complete / transfer complete / decode complete / lease expiry）、workload+seed 重放。`EventQueue`/`run`/`_dispatch`/各 handler/`Arrival`/`generate_workload`/`Metrics` 均已实现。
- [ ] **1.4b 环境配置 schema + loader** — `config/`：YAML schema（workers / topology / cache_tiers / device_perf / framework），loader 生成 `Environment`（静态 `Worker`/`Link` + 性能参数）；不含运行时状态。
- [ ] **1.5 基线策略** — `policies/baselines.py`：Round Robin、Power of Two、Least Queue、近似 Cache Aware，均实现 `SchedulingPolicy`。
- [ ] **1.6 性能模型 + 测试脚手架** — `core/performance.py`（把 `costs.py` 占位升级为 `PerformanceModel` 接口：prefill queue / cache readiness / prefill compute / KV transfer / decode queue 估计）+ `tests/`（确定性、决策解释字段完整性）。

### 1.2 领域模型清单（已实现于 `core/domain.py`）

| 类型 | 说明 |
| --- | --- |
| `Request` | request_id、prompt_length、prefix_ids、estimated_output_length、priority、tenant、TTFT/TPOT SLO |
| `Worker` | 静态身份/能力：role、model、node/rack、容量 |
| `WorkerReport` | 动态遥测：health、active_requests、queued_prompt_tokens、速率、free_kv_blocks、transfer_queue_depth、observed_at |
| `CacheObservation` | prefix_id、reusable_tokens、tier、readiness、size、generation、observed_at |
| `Link` | 链路：带宽、固定时延、在途字节 |
| `TransferRoute` | KV 传输路径（hops + links） |
| `PhaseCostEstimate` | 分阶段成本估计（含 `total_s`） |
| `Reservation` | decode 容量逻辑预留（generation + lease expiry） |
| `DecisionBreakdown` | 决策解释（候选数、被拒原因、理由） |
| `ExecutionPlan` | 完整执行计划（P/D pair + reuse 动作 + 成本 + 预留 + 路由 + 解释） |
| `Rejection` | 类型化拒绝 |

## 6. 第 2 周：PD correctness

**验收目标**：带故障注入的生命周期模拟全程无 reservation leak / orphan / 负容量，每个决策输出完整 reason breakdown。

- [ ] **2.1 联合 P/D pair 候选生成与枚举** — 过滤（health/模型/KV 容量/约束/deadline）+ 枚举可行 (P,D) + 成本打分选最低。
- [ ] **2.2 Decode reservation** — 结构（request id、generation、kv blocks、lease expiry）、reserve/release/expire、**prefill 前先 reserve**。
- [ ] **2.3 请求生命周期状态机** — `queued → decode-reserved → cache-lookup → prefilling → transferring → decode-ready → decoding → terminal`；cancellation/failure 从任意非终态可达。
- [ ] **2.4 取消/超时/重试语义** — attempt generation、旧 generation 事件忽略、lease 过期回收。
- [ ] **2.5 生命周期不变量测试** — 无泄漏/无 orphan/无负容量 + 三种故障注入。
- [ ] **2.6 决策解释** — 每个 accept/reject 输出 feasible 候选数、被拒原因、各成本项。

## 7. 里程碑 3–6 摘要

- **M3 Cache & topology**：三级缓存（L1 GPU/L2 CPU/L3 external）容量/时延/带宽/并发；fetch-vs-recompute 决策（按"time-to-ready"最小化而非最长前缀）；链路争用。
- **M4 Evaluation**：workload 生成器（共享 system prompt、分支 agent 历史、随机 prompt、混合长度、热点 tenant、取消风暴）；拓扑场景（均匀/异构/跨机架/争用）；基线对比 + 消融；报告指标（p50/p95/p99 TTFT、TPOT、SLO goodput、transferred bytes、recomputed tokens、cache hit by tier、fairness、正确性失败）。
- **M5 SGLang integration**：Gateway Adapter（把 Gateway request/worker 状态翻译进接口、通过既有 PD 路径派发、导出决策指标）；telemetry fallback；fake transfer backend + 小模型端到端 demo。
- **M6 Portfolio release**：架构与正确性叙事、可复现命令、结果图表、录屏 demo。

## 8. 验收清单（对齐 PRD 的 acceptance criteria）

- [ ] 调度对相同输入确定性输出。
- [ ] 每个基线 + SplitKV 策略都走同一个实验接口。
- [ ] 模拟器跑完全部生命周期 + 故障注入场景，无 reservation leak / 非法状态迁移。
- [ ] SGLang Adapter 完成开启/关闭 SplitKV 的端到端 PD 请求。
- [ ] 至少一个受控 workload 证明"独立 P/D 选择是次优的"。
- [ ] 至少一个受控 workload 证明"最长远端前缀不总是最低 TTFT"。
- [ ] 消融报告分别归因 pair selection / topology / cache feedback。
- [ ] 所有图表标注 measured / profile-derived / simulated。
- [ ] p99 决策时延 ≤ 1ms（16 P + 32 D worker 的最大候选集，开发机）。

## 9. 主要风险与缓解（摘要，详见 PRD）

1. 变成纯模拟器没有真实集成 → 端到端 PD 请求设为验收项。
2. 重复造 SGLang 策略轮子 → 既有策略仅作为基线。
3. telemetry 侵入式 → 可选上报 + 保守 fallback。
4. 成本模型不准 → 全量暴露估计 + 小模型校准 + 误差分布报告。
5. pair 枚举太贵 → 先测时延，超预算再加剪枝。
6. 模拟结论不迁移 → 明确假设，不宣称绝对生产性能。
