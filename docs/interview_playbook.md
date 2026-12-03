# 核心系统设计问题梳理

本文汇总异构计算 Runtime 与 AI 芯片底层软件领域最具代表性的系统设计问题，以“结构图 + 核心要点 + 本仓库实验数据”的形式呈现，便于快速复盘。

---

## 问题 1：LLM 推理中 Prefill 与 Decode 阶段的瓶颈差异及优化策略

```mermaid
flowchart LR
    subgraph Pre["Prefill 阶段 (处理完整 Prompt，M 较大)"]
        P1["算术强度高 -> 算力受限 (Compute-Bound)"] --> P2["优化方向：矩阵计算单元映射、FlashAttention、W8A8"]
    end
    subgraph Dec["Decode 阶段 (单步生成 1 Token，M 较小)"]
        D1["算术强度低 -> 带宽受限 (Memory-Bound)"] --> D2["优化方向：W4A16 仅权重量化、Batching、Paged KV、Graph Replay"]
    end
```

**核心要点**：
1. Prefill 阶段线性层为大尺寸 GEMM，性能瓶颈主要在矩阵计算单元利用率以及 Attention 的 $O(N^2)$ 中间显存访问。
2. Decode 阶段线性层退化为 GEMV（或极小 Batch GEMM），瓶颈集中在模型权重与 KV Cache 的 HBM 读取带宽，以及高频短算子的 Host 发射开销。
3. **本仓库实测数据（RTX 4060 Ti，`bench_gemm`）**：`M=1` 与 `M=8` 的单次耗时接近（约 `30.5 us`），而 `M=8` 时有效算力由 `68.6 GFLOPS` 提升至 `548.4 GFLOPS`（约 8 倍），直观验证了 Decode 阶段的带宽瓶颈特性与 Batching 收益。

---

## 问题 2：带显式片上 SRAM 的自研 NPU 与 GPU 在 Runtime 设计上的核心差异

| 维度 | GPU（CUDA 架构） | 自研 NPU（如 SimNPU / 典型 DSA） |
|---|---|---|
| **片上存储管理** | 硬件自动管理 L1/L2 Cache + 可编程 Shared Memory | 显式片上 Scratchpad SRAM，完全由编译器与 Runtime 调度数据搬运 |
| **数据搬运机制** | 线程访存指令隐式触发（及 `cp.async`） | 独立 DMA 引擎执行片内外搬运，通常有严格地址与长度对齐约束（如 256B） |
| **并发与同步重心** | 高占用率多线程切换隐藏访存延迟 | 显式分块（Tiling）、Ping/Pong 双缓冲及跨引擎 Fence 同步 |

- **本仓库对应验证**：`SimNpuDevice` 建模了 2MB 片上 SRAM 约束下的分块选择、DMA/Cube 异步调度及双缓冲重叠率计算，可在 Perfetto 中直接观测流水线重叠变化。

---

## 问题 3：芯片早期 Bring-up 阶段出现精度异常或性能不达标时的系统排查路径

```mermaid
flowchart LR
    Bug["芯片或仿真异常"] --> Acc["`精度异常排查
    1) 固定输入对比 CPU FP32 参考值
    2) 逐层二分定位首个发散算子
    3) 核查对齐、布局、同步与累加位宽`"]
    Bug --> Perf["`性能异常排查
    1) 通过 Perfetto 定位发射空隙与流水气泡
    2) 结合 Roofline 判定算力或带宽受限
    3) 按瓶颈类型实施对应优化`"]
```

**早期软硬件协同调试常见根因**：
1. DMA 源/目的地址或搬运长度未满足硬件 Burst 对齐（如 256B），或分块边界（Tail Tile）处理越界。
2. 上下游算子数据布局不一致（如上游输出 `FractalNZ`，下游按 `RowMajor` 解析）。
3. 异步引擎间缺少 `Fence` 同步原语，导致读后写/写后读（RAW/WAR）数据竞争。
4. 低精度算子未使用足够位宽的累加器（如 INT8 未采用 INT32 累加）或 FP16 指数运算未做最大值归一化导致溢出。

---

## 问题 4：算子融合与数据布局优化的收益来源及负优化边界

```mermaid
flowchart LR
    OK["`正向收益
    减少中间张量 HBM 读写次数 + 降低 Kernel Launch 开销`"]
    BAD["`负优化风险
    过度融合导致寄存器溢出或 SRAM 压力过大（双缓冲退化）
    缺乏全局规划的布局转换引入额外 DMA 开销`"]
```

- **工程原则**：优先融合访存密集型算子链（如 `Residual + RMSNorm`、`Bias + SiLU + Mul`）；常量权重布局转换在编译期离线完成，激活张量通过布局传播（Layout Propagation）尽量消除冗余转换。

---

## 问题 5：Runtime 内存池的必要性及异步执行下的核心风险

```mermaid
flowchart LR
    M1["`动态请求 -> 缓存分配器 (Caching Allocator)
    Size-Class 分桶 + Split/Coalesce + 256B 对齐`"]
    M2["`静态计算图 -> 静态内存规划 (Static Memory Planner)
    基于生命周期区间复用固定偏移，运行期零分配`"]
    PIT["`异步回收风险：Host 侧逻辑释放 != Device 执行完毕
    必须绑定同步 Event 实现延迟回收 (Deferred Free)`"]
    M1 --> PIT
```

---

## 知识主题速查索引

| 讨论主题 | 技术文档 | 对应代码与工具 |
|---|---|---|
| C++ / OS / 浮点 / 并行 / C ABI 基础 | [基础篇（01–05）](learning_map.md) | `benchmarks/bench_foundations.cpp` |
| 硬件层级与 Roofline 分析 | [06. 异构硬件与 Roofline](notes/06_hardware_and_roofline.md) | `bench_gemm`、`tools/plot_roofline.py` |
| Runtime 调度、命令队列与内存规划 | [07. Runtime 与内存管理](notes/07_runtime_and_memory.md) | `include/hrl/hal/`、`src/runtime/` |
| GEMM、双缓冲、布局与量化 | [08. 算子优化与量化](notes/08_gemm_layout_and_quant.md) | `src/backends/`、`src/kernels/` |
| LLM 推理、FlashAttention、KV Cache 与多卡 | [09. LLM 推理与多卡扩展](notes/09_llm_inference_and_scaling.md) | `workloads/tiny_llm/` |
| 图优化、Lowering 与编译器生态 | [10. 计算图 IR 与编译器](notes/10_graph_ir_and_compiler.md) | `src/ir/`、`src/compiler/`、`labs/` |
| 协同调试与 Perfetto 性能剖析 | [11. 协同调试与性能分析](notes/11_codebug_and_profiling.md) | `src/debug/`、`src/profiler/`、`tools/inspect_trace.py` |
