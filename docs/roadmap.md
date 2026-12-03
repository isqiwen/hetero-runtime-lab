# 双轨演进路线图 (`roadmap.md`)

> 策略：**先用 4 周打通面试最高频的 4 个里程碑（M1–M4），再按需向编译器生态与系统级能力深耕（M5–M8）。**

---

## 1. 演进总览图

```mermaid
flowchart LR
    M0["M0 基座 (已完成)\nHAL + CPU/SimNPU/CUDA\nTrace + Verifier + Roofline"]
    M1["M1 Runtime 核心\n内存池 + 静态规划\n异步 Stream/Fence"]
    M2["M2 算子与量化\nGEMM 多级优化\nFlashAttn + W4A16/W8A8"]
    M3["M3 图 IR 与 Pass\n融合 / SRAM 拆分\n布局消除 + 指令 Lowering"]
    M4["M4 Tiny-LLM 闭环\nPrefill/Decode\nPaged KV + 故障注入排错"]
    M5["M5+ 长期深耕\nMLIR / Triton / TensorCore\nContinuous Batching"]

    M0 --> M1 --> M2 --> M3 --> M4 --> M5
```

---

## 2. 轨道 A：4 周面试高 ROI 冲刺表

| 周期 | 里程碑 | 对应学习笔记 | 要写的核心代码 | 量化验收成果（写进简历 / 面试展示） |
|---|---|---|---|---|
| **已完成** | **M0 基座** | [L1 硬件与 Roofline](notes/01_hardware_and_roofline.md) | `core`、`hal`、三后端、`tracer`、`verifier` | 三预设测试全绿 + Roofline 图 + Perfetto Trace |
| **Week 1** | **M1 Runtime** | [L2 Runtime 与内存](notes/02_runtime_and_memory.md) | `src/runtime/`: CachingAllocator、StaticMemoryPlanner、StreamScheduler | 分配耗时降 >50x；静态规划峰值内存降 40%~70%；异步重叠率对比 |
| **Week 2** | **M2 算子优化** | [L3 GEMM 与量化](notes/03_gemm_layout_and_quant.md) | `src/kernels/`: CPU/CUDA GEMM 演进、RMSNorm/RoPE/FlashAttn、FractalNZ、W4A16/W8A8 | GEMM 阶梯加速曲线 + `M=1` Decode 带宽利用率提升 |
| **Week 3** | **M3 图编译** | [L5 图 IR 与编译](notes/05_graph_ir_and_compiler.md) | `src/ir/` + `src/compiler/`: Graph IR、融合/拆分/布局/PTQ/Lowering | 融合前后 HBM 流量 & Launch 次数对比 + 自动生成 SimNPU 指令流 |
| **Week 4** | **M4 LLM & Co-Debug** | [L4 LLM 推理](notes/04_llm_inference_engine.md) & [L6 协同排错](notes/06_codebug_and_profiling.md) | `workloads/tiny_llm/` + 故障注入复现器 | 端到端 Prefill/Decode + Paged KV + 3 类硬件 Bug 现场定界演示 |

---

## 3. 轨道 B：长期深耕路线（3–6 个月）

| 阶段 | 深耕方向 | 落点目录 | 核心产出 |
|---|---|---|---|
| **M5** | **AI 编译器实战（JD 加分项）** | `labs/compiler_ecosystem/` | MLIR `linalg` Tiling Lowering + Triton Fused RMSNorm/FlashAttn vs 手写 CUDA 对比 |
| **M6** | **极致 GPU/NPU Kernel** | `src/backends/cuda/` & `sim_npu/` | Tensor Core (`wmma`/`mma.sync`)、`cp.async`、FlashDecoding、KV Cache INT8 |
| **M7** | **服务调度与多卡互联** | `src/runtime/` | Continuous Batching、Tensor Parallelism (`AllReduce` 通信与计算重叠建模) |
| **M8** | **底层系统与驱动工程** | `src/hal/` & `tools/` | `perf` / `ncu` 深度分析、稳定 C ABI 封装、零拷贝 RingBuffer IPC |
