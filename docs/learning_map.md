# 知识体系导图（01 至 11）

本导图按由浅入深的顺序组织异构计算 Runtime 领域的核心知识模块，分为 **基础篇（01–05）** 与 **进阶篇（06–11）**，并与本仓库源码和微基准一一对应。

---

## 1. 整体学习脉络

```mermaid
flowchart LR
    P1["`基础篇（01–05）
    C++ 底层 / OS 与 Cache
    张量与浮点 / SIMD 与 GPU
    Linux 库部署与 C ABI`"]
    P2["`硬件与运行时（06–07）
    异构硬件与 Roofline
    内存池 / 静态规划 / RingBuffer`"]
    P3["`算子与 LLM 负载（08–09）
    GEMM / 双缓冲 / 布局 / 量化
    FlashAttn / PagedKV / 多卡并行`"]
    P4["`编译器与协同调试（10–11）
    Graph IR / 优化 Pass / MLIR
    Golden Diff 与 Perfetto 剖析`"]

    P1 --> P2 --> P3 --> P4
```

---

## 2. 基础篇（01–05）：前置系统与并行基础

| 文档 | 核心知识点 | 对应代码与实验 |
|---|---|---|
| [01. 现代 C++ 系统编程基础](notes/01_cpp_systems_foundations.md) | 内存对齐与 64B 伪共享；RAII、移动语义与智能指针开销；无锁队列 `acquire`/`release` 内存序 | `tensor.{hpp,cpp}`、`bench_foundations`、`CMakePresets.json(asan)` |
| [02. 计算机体系结构与 Linux 系统基础](notes/02_arch_and_linux_os.md) | Cache Line 与空间/时间局部性；虚拟内存与锁页内存（Pinned Memory）；`ioctl`/`mmap` 与中断/轮询 | `cpu_device.cpp`、`sim_npu_device.cpp`、`bench_foundations` |
| [03. 张量存储原理、浮点格式与算子数学](notes/03_math_tensor_and_fp.md) | 一维存储与 `Shape`/`Strides` 视图；FP32/BF16/FP16/FP8/INT8 位宽与溢出；GEMM $2MNK$ 估算 | `types.cpp`、`tensor.cpp`、`verifier.cpp`、`bench_foundations` |
| [04. 并行计算基础：CPU SIMD 与 GPU 执行模型](notes/04_parallel_simd_and_gpu.md) | OpenMP 核间并行与 AVX2 SIMD；GPU `Grid -> Block -> Warp -> Thread`；合并访存、Bank 冲突与占用率 | `cpu_device.cpp`、`cuda_device.cu`、`bench_foundations_cuda.cu` |
| [05. Linux 静/动态库部署与 C ABI 边界](notes/05_linux_deploy_and_c_abi.md) | `.a`/`.so` 链接与 `ldd`/`nm`/`RPATH` 排错；`extern "C"` 不透明句柄与 ABI 稳定性 | `CMakeLists.txt`、`Makefile`、`.github/workflows/ci.yml` |

---

## 3. 进阶篇（06–11）：异构 Runtime 核心领域

| 文档 | 核心知识点 | 对应代码与里程碑 |
|---|---|---|
| [06. 异构硬件架构与 Roofline 性能模型](notes/06_hardware_and_roofline.md) | GPU 隐式缓存与 NPU 显式 SRAM 差异；PCIe/HBM/SRAM 带宽层级；Roofline 算术强度与瓶颈判定 | `hrl_cli`、`bench_gemm`、`plot_roofline.py` |
| [07. Runtime 架构、指令调度与内存管理](notes/07_runtime_and_memory.md) | RingBuffer、Doorbell 与 Fence 协同流程；缓存内存池与延迟释放；静态内存规划区间复用 | `src/hal/`、`src/backends/sim_npu/`、[M1] `src/runtime/` |
| [08. 核心算子优化：GEMM、双缓冲、数据布局与量化](notes/08_gemm_layout_and_quant.md) | 分块复用与 Ping/Pong 双缓冲流水；`RowMajor` 与 `FractalNZ` 布局；`W8A8` 与 `W4A16` 量化原理 | `src/backends/`、[M2] `src/kernels/` |
| [09. 大语言模型推理引擎与多卡并行扩展](notes/09_llm_inference_and_scaling.md) | Prefill 与 Decode 瓶颈；FlashAttention；Paged KV Cache；多卡 DP/TP/PP 与通信计算重叠 | `bench_gemm`、[M4] `workloads/tiny_llm/` |
| [10. 计算图 IR、优化 Pass 与 AI 编译器生态](notes/10_graph_ir_and_compiler.md) | 算子融合、SRAM 拆分与布局传播消除；指令 Lowering；XLA/TVM/MLIR/Triton/LLVM 分层 | [M3] `src/ir/`、`src/compiler/`、`labs/compiler_ecosystem/` |
| [11. 软硬件协同调试与性能分析方法](notes/11_codebug_and_profiling.md) | 精度异常二分定位与五类硬件根因；Perfetto 时间线识别 Launch/Bubble 瓶颈；Golden Diff 判据 | `src/debug/`、`src/profiler/`、`inspect_trace.py` |

---

## 4. 学习与验证闭环

```mermaid
flowchart TD
    A["`1) 阅读对应章节图解文档
    掌握核心架构图、表格与公式`"] --> B["`2) 对照源码并运行实机实验
    执行 make foundations / demo / bench`"]
    B --> C["`3) 结合 Roofline 与 Perfetto 复盘指标
    定位算力、带宽或调度瓶颈`"]
    C --> D["4) 进入下一章节或开展对应里程碑开发"]
```

---

## 5. 关联文档

- 系统架构说明：[architecture.md](architecture.md)
- 开发路线图：[roadmap.md](roadmap.md)
- 核心系统设计问题：[interview_playbook.md](interview_playbook.md)
- 架构决策记录：[adr/0001-layered-hal-and-sim-npu.md](adr/0001-layered-hal-and-sim-npu.md)
- 运行产物目录规范：[../outputs/README.md](../outputs/README.md)
