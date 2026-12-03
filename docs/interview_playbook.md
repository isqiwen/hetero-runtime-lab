# 图解面试高频题速查手册 (`interview_playbook.md`)

> 用法：每题只背 **1 张图 + 3 句话 + 1 个仓库实测数据**，面试时直接画图讲逻辑。

---

## 题 1：LLM 的 Prefill 和 Decode 有什么本质区别？怎么优化？

```mermaid
flowchart LR
    subgraph Pre["Prefill (读整段 Prompt, M 很大)"]
        P1["算术强度高 -> Compute-Bound"] --> P2["优化：Cube/TensorCore + FlashAttn + W8A8"]
    end
    subgraph Dec["Decode (每次生 1 Token, M 很小)"]
        D1["算术强度极低 -> Memory-Bound"] --> D2["优化：W4A16 减权重带宽 + Batching + Paged KV + Graph Replay"]
    end
```

**3 句必杀结论**：
1. Prefill 是大矩阵乘（GEMM），卡 **算力** 和 Attention 的 $O(N^2)$ 显存读写；
2. Decode 退化为矩阵乘向量（GEMV），卡 **权重 + KV Cache 的 HBM 带宽** 和小算子 Launch 开销；
3. **本仓库实测（RTX 4060 Ti `bench_gemm`）**：`M=1` 与 `M=8` 耗时几乎相同（`~30.5 us`），Batch=8 算力直接白嫖翻 8 倍（`68.6 -> 548.4 GFLOPS`）。

---

## 题 2：自研 NPU（带片上 SRAM）与 GPU 的 Runtime 核心差异？

| 对比项 | GPU (CUDA) | 自研 NPU (DSA / SimNPU) |
|---|---|---|
| **片上内存** | 硬件 Cache 自动管 + SharedMem | **显式 Scratchpad SRAM，软件全权负责搬进搬出** |
| **数据搬运** | 线程访存隐式搬运 | **独立 DMA 引擎** + 严格对齐（如 256B） |
| **核心调度** | 隐藏线程延迟（Warp 切换） | **Tiling 切块 + Ping/Pong 双缓冲 + Fence 同步 DMA/Cube** |

> **本仓库实测**：`SimNpuDevice` 建模了 2MB SRAM 约束下的自动 Tile 切分与 DMA/Cube 乒乓双缓冲，在 Perfetto 中可直接看到 Overlap 从 0% 提升到 50%~87.5%。

---

## 题 3：芯片早期 Bring-up，模型掉点或性能不达标怎么排错？

```mermaid
flowchart LR
    Bug["芯片异常"] --> Acc["精度不对：\n1.固定输入比 Golden (Cosine/SNR)\n2.逐层二分定位首个坏算子\n3.查对齐/布局/Fence/累加溢出"]
    Bug --> Perf["性能不达标：\n1.看 Perfetto 找空隙 (Launch / Bubble)\n2.看 Roofline 定性 (算力 / 带宽)\n3.对症下药 (融合/双缓冲/量化)"]
```

**面试官最爱听的 4 个具体硬件坑**：
1. DMA 首地址/长度未满足 **256B 对齐** 或尾部 Tail Tile 越界；
2. 上下游 **Layout 错配**（上游产出 `FractalNZ`，下游按 `RowMajor` 读）；
3. DMA 和 Cube 之间少插 **Fence** 导致竞态（还没搬完就算了）；
4. INT8 乘加未用 **INT32 累加器** 或 FP16 Softmax 未减最大值导致溢出 NaN。

---

## 题 4：算子融合与布局优化何时提速，何时反而变慢？

```mermaid
flowchart LR
    OK["正向收益：\n砍掉中间 HBM 读写 + 减少 Kernel Launch"]
    BAD["负优化边界：\n融合过深 -> 寄存器/SRAM 爆掉 -> Spill 或双缓冲退化\n无收益的布局转换 -> 白花额外 DMA 带宽"]
```

- **原则**：Memory-Bound 链路（`Residual + RMSNorm`、`Bias + SiLU + Mul`）优先融；布局转换靠编译期 **全局传播 + 抵消冗余转换**，权重全部离线重排。

---

## 题 5：Runtime 为什么要自建内存池？异步执行有什么大坑？

```mermaid
flowchart LR
    M1["动态请求 -> Caching Allocator\nSize-Class 分桶 + Split/Coalesce + 256B 对齐"]
    M2["静态计算图 -> Static Memory Planner\nLiveness 活跃区间复用 -> 运行期零 malloc"]
    PIT["最大异步坑：Host 释放 != Device 用完\n必须绑定 Event 延迟回收 (Deferred Free)！"]
    M1 --> PIT
```

---

## 6. JD 全要素 10 秒速查表

| 面试官问到 | 直接翻开哪篇笔记 | 直接展示仓库哪部分 |
|---|---|---|
| 硬件与瓶颈分析 | [L1 硬件与 Roofline](notes/01_hardware_and_roofline.md) | `bench_gemm` + `plot_roofline.py` |
| Runtime / 内存 / 指令队列 | [L2 Runtime 与内存](notes/02_runtime_and_memory.md) | `include/hrl/hal/` + `src/runtime/` |
| GEMM / 布局 / 量化 | [L3 GEMM 与量化](notes/03_gemm_layout_and_quant.md) | `src/backends/` + `src/kernels/` |
| LLM 推理 / KV Cache | [L4 LLM 推理](notes/04_llm_inference_engine.md) | `workloads/tiny_llm/` |
| 图优化 / MLIR / Triton | [L5 图 IR 与编译](notes/05_graph_ir_and_compiler.md) | `src/ir/` + `src/compiler/` + `labs/` |
| 协同调试 / Perfetto | [L6 协同排错](notes/06_codebug_and_profiling.md) | `src/debug/` + `src/profiler/` + `inspect_trace.py` |
