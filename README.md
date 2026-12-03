# hetero-runtime-lab

面向异构计算架构（CPU / GPU / 虚拟 NPU）的轻量级 C++20 AI Runtime、算子优化与工具链实验项目。项目聚焦底层运行时抽象、内存管理、异构调度、图优化及软硬件协同分析，提供可复现的基准测试与可视化观测能力。

---

## 系统架构

```mermaid
flowchart TD
    WL["上层负载：Tiny-LLM (Prefill/Decode + KV Cache) 与 CLI"]
    IR["图编译层：Graph IR -> 算子融合 / SRAM 分块 / 布局优化 / 量化 / 指令 Lowering"]
    RT["运行时层：内存池 / 静态内存规划 / 异步 Stream 与 RingBuffer 调度"]
    HAL["硬件抽象层 (HAL)：Tensor / Buffer / CommandPacket / 同步原语"]
    CPU["CPU 后端\nFP32 参考实现"]
    CUDA["CUDA 后端\nGPU 实机执行"]
    NPU["SimNPU 后端\nHBM-SRAM 与 DMA/Cube 仿真"]
    DBG["观测与验证：Perfetto Trace / Roofline 分析 / 数值校验"]

    WL --> IR --> RT --> HAL
    HAL --> CPU
    HAL --> CUDA
    HAL --> NPU
    CPU -. 基准比对 .-> DBG
    CUDA -. 实机指标 .-> DBG
    NPU -. 指令与周期 .-> DBG
```

---

## 项目文档

| 文档 | 内容概览 |
|---|---|
| [系统架构说明](docs/architecture.md) | 整体分层数据流、HAL 对象关系、SimNPU 仿真模型与验证闭环 |
| [开发路线图](docs/roadmap.md) | M0–M4 核心里程碑与 M5–M8 进阶扩展规划 |
| [知识体系导图](docs/learning_map.md) | 基础篇（01–05）至进阶篇（06–11）知识脉络与代码映射 |
| [核心系统设计问题](docs/interview_playbook.md) | Runtime 典型系统设计问题、结构图与本仓库实测数据 |
| [架构决策记录（ADR-0001）](docs/adr/0001-layered-hal-and-sim-npu.md) | 分层 HAL 与 CPU/CUDA/SimNPU 三后端选型权衡 |

---

## 专题技术笔记（由基础至进阶）

### 基础篇（01–05）：前置系统与并行基础

| 文档 | 核心主题 |
|---|---|
| [01. 现代 C++ 系统编程基础](docs/notes/01_cpp_systems_foundations.md) | 内存对齐、伪共享、RAII、移动语义、无锁内存序与检错工具 |
| [02. 计算机体系结构与 Linux 系统基础](docs/notes/02_arch_and_linux_os.md) | Cache 局部性、锁页内存（Pinned Memory）、`mmap`/`ioctl`、中断与轮询 |
| [03. 张量存储原理、浮点格式与算子数学](docs/notes/03_math_tensor_and_fp.md) | Shape/Strides 视图、IEEE 754 浮点位宽、GEMM 与归一化算子分析 |
| [04. 并行计算基础：CPU SIMD 与 GPU 执行模型](docs/notes/04_parallel_simd_and_gpu.md) | OpenMP/AVX2、SIMT 线程层级、合并访存、Bank 冲突与占用率 |
| [05. Linux 静/动态库部署与 C ABI 边界](docs/notes/05_linux_deploy_and_c_abi.md) | `.a`/`.so` 链接、`ldd`/`nm`/`RPATH` 排错与 `extern "C"` ABI 规范 |

### 进阶篇（06–11）：异构 Runtime 核心领域

| 文档 | 核心主题 |
|---|---|
| [06. 异构硬件架构与 Roofline 性能模型](docs/notes/06_hardware_and_roofline.md) | CPU/GPU/NPU 架构差异、存储层级带宽、Roofline 瓶颈判定 |
| [07. Runtime 架构、指令调度与内存管理](docs/notes/07_runtime_and_memory.md) | RingBuffer/Doorbell/Fence 交互、缓存内存池、静态内存规划 |
| [08. 核心算子优化：GEMM、双缓冲、数据布局与量化](docs/notes/08_gemm_layout_and_quant.md) | 矩阵分块、双缓冲流水、RowMajor 与 FractalNZ、W8A8 与 W4A16 |
| [09. 大语言模型推理引擎与多卡并行扩展](docs/notes/09_llm_inference_and_scaling.md) | Prefill 与 Decode、FlashAttention、Paged KV Cache、DP/TP/PP 多卡并行 |
| [10. 计算图 IR、优化 Pass 与 AI 编译器生态](docs/notes/10_graph_ir_and_compiler.md) | 算子融合/拆分、布局传播消除、指令 Lowering、MLIR/Triton/LLVM 分层 |
| [11. 软硬件协同调试与性能分析方法](docs/notes/11_codebug_and_profiling.md) | 精度排错决策树、性能排错决策树、Perfetto 时间线分析 |

---

## 目录结构

| 目录 | 职责 | 状态 |
|---|---|---|
| `include/hrl/`、`src/core/`、`src/hal/` | Tensor、Buffer、Layout、统一设备接口、CommandPacket | v0.1 已实现 |
| `src/backends/{cpu,sim_npu,cuda}/` | CPU 参考后端、SimNPU 虚拟加速器后端、CUDA 实机后端 | v0.1 已实现 |
| `src/profiler/`、`src/debug/` | Perfetto Trace 导出与数值一致性校验器 | v0.1 已实现 |
| `workloads/cli/`、`benchmarks/`、`tools/` | 命令行验证程序、微基准测试、Roofline/Trace 分析脚本 | v0.1 已实现 |
| [`outputs/`](outputs/README.md) | 统一运行产物目录（`traces/`、`benchmarks/`、`plots/`、`dumps/`、`ir/`） | v0.1 已实现 |
| `src/runtime/` | 缓存分配器、静态内存规划器、异步 Stream 调度器 | M1 规划中 |
| `src/kernels/` | GEMM 多级优化、RMSNorm/RoPE/FlashAttention、量化算子 | M2 规划中 |
| `src/ir/`、`src/compiler/` | 轻量级 SSA Graph IR 与 PassManager | M3 规划中 |
| `workloads/tiny_llm/` | Llama/Qwen 结构极简推理引擎与 Paged KV Cache | M4 规划中 |
| `labs/compiler_ecosystem/` | MLIR / Triton / LLVM 独立实验区 | M5+ 规划中 |

---

## 环境与依赖

核心库 `hrl_core` 保持零第三方 C++ 依赖（不引入 Conan / vcpkg），基础工具链与可选组件如下：

| 类别 | 依赖项 | 是否必需 | 说明 |
|---|---|---|---|
| **构建工具链** | Linux、CMake >= 3.24、Ninja、GCC >= 12 或 Clang >= 16 | 必需 | 编译 C++20 核心库与 CTest 测试 |
| **C++ 第三方库** | 无 | — | 仅依赖 C++20 标准库与内置轻量测试框架 |
| **并行与 GPU** | OpenMP；CUDA Toolkit >= 12.x | 可选 | CPU 多线程与 CUDA 后端；glibc >= 2.41 + CUDA 12.4 建议配合 Clang 19（`cuda-release` 默认） |
| **Python 脚本** | Python >= 3.10；`numpy`、`matplotlib`（见 [tools/requirements.txt](tools/requirements.txt)） | 可选 | `inspect_trace.py` 仅使用标准库；`plot_roofline.py` 依赖绘图库 |

---

## 快速开始

所有运行产物默认输出至 [`outputs/`](outputs/README.md) 对应子目录（已由 `.gitignore` 排除，不污染仓库根目录）。默认构建预设为 `PRESET=cuda-release`，无 GPU 环境可指定 `PRESET=release`。

```bash
make test           # 编译并运行单元测试与跨后端一致性测试（make asan 启用 ASan/UBSan）
make foundations    # 运行基础硬件微基准（伪共享、Cache 局部性、浮点精度、GPU 合并访存与 Bank 冲突）
make demo           # 运行跨后端 GEMM 校验，导出 Perfetto Trace 与指令流日志至 outputs/
make bench          # 运行 LLM Prefill/Decode GEMM 基准并生成 Roofline 图至 outputs/
make clean-outputs  # 清理 outputs/ 下的运行产物（保留目录结构）
```
