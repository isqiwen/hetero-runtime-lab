# 开发路线图

本项目采用分阶段迭代模式：第一阶段（M0–M4）聚焦构建端到端的异构 Runtime 与轻量级推理闭环；第二阶段（M5–M8）逐步扩展至 AI 编译器生态与系统级调度能力。

---

## 1. 阶段演进

```mermaid
flowchart LR
    M0["`M0 工程基座 (已完成)
    HAL + CPU/SimNPU/CUDA
    Trace + Verifier + Roofline`"]
    M1["`M1 运行时核心
    缓存内存池 + 静态规划
    异步 Stream 与 Fence`"]
    M2["`M2 算子与量化
    GEMM 多级优化
    FlashAttn + W4A16/W8A8`"]
    M3["`M3 图 IR 与编译 Pass
    算子融合与 SRAM 拆分
    布局优化 + 指令 Lowering`"]
    M4["`M4 极简 LLM 闭环
    Prefill/Decode
    Paged KV + 故障注入验证`"]
    M5["`M5+ 进阶扩展
    MLIR / Triton / TensorCore
    Continuous Batching`"]

    M0 --> M1 --> M2 --> M3 --> M4 --> M5
```

---

## 2. 第一阶段里程碑（M0–M4）

| 里程碑 | 建议周期 | 关联技术文档 | 核心开发任务 | 量化验收标准 |
|---|---|---|---|---|
| **M0 基座** | 已完成 | [基础篇 01–05](learning_map.md) / [06. 硬件与 Roofline](notes/06_hardware_and_roofline.md) | `core`、`hal`、三后端、`tracer`、`verifier`、`bench_foundations` | `release`/`asan`/`cuda-release` 测试全通过，Roofline 与 Trace 链路跑通 |
| **M1 运行时** | 第 1 周 | [07. Runtime 与内存](notes/07_runtime_and_memory.md) | `src/runtime/`：缓存分配器、静态内存规划器、异步 Stream 调度 | 分配延迟相对原生接口降低 1–2 个数量级；静态规划峰值内存降低 40%–70%；验证异步流水重叠率 |
| **M2 算子库** | 第 2 周 | [08. 算子与量化](notes/08_gemm_layout_and_quant.md) | `src/kernels/`：CPU/CUDA 多级 GEMM、RMSNorm/RoPE/FlashAttention、FractalNZ、W4A16/W8A8 | 输出多版本 GEMM 加速比曲线与 Roofline 利用率，全部算子通过数值校验 |
| **M3 图编译** | 第 3 周 | [10. 图 IR 与编译](notes/10_graph_ir_and_compiler.md) | `src/ir/`、`src/compiler/`：SSA Graph IR、融合/拆分/布局消除/量化 Pass 及指令 Lowering | 输出优化前后 IR 对比、HBM 访存降幅及自动生成的 `SimNPU` 指令流 |
| **M4 推理闭环** | 第 4 周 | [09. LLM 与多卡](notes/09_llm_inference_and_scaling.md) / [11. 协同调试](notes/11_codebug_and_profiling.md) | `workloads/tiny_llm/` + 故障注入测试框架 | 跑通 Prefill/Decode 与 Paged KV Cache，支持 3 类典型硬件异常的自动定界 |

---

## 3. 第二阶段扩展规划（M5–M8）

| 阶段 | 方向 | 对应目录 | 核心内容 |
|---|---|---|---|
| **M5** | **编译器生态实践** | `labs/compiler_ecosystem/` | MLIR `linalg` 分块 Lowering；Triton 融合算子与手写 CUDA 性能及 PTX 对比 |
| **M6** | **高阶算子与特性** | `src/backends/cuda/`、`sim_npu/` | Tensor Core（`wmma`/`mma.sync`）、`cp.async` 异步拷贝、FlashDecoding、KV Cache 量化 |
| **M7** | **服务调度与多卡模型** | `src/runtime/` | Continuous Batching、张量并行 `AllReduce` 通信与计算重叠建模 |
| **M8** | **底层系统与接口封装** | `src/hal/`、`tools/` | `perf`/`ncu` 性能剖析、稳定 C ABI 封装、零拷贝 RingBuffer 通信原型 |
