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

## 技术文档导航（由基础至进阶）

| 阶段 | 文档 | 核心主题 |
|---|---|---|
| **总览** | [知识体系导图](docs/learning_map.md) | L0 至 L6 阶梯式知识结构与实践索引 |
| **L0-A** | [现代 C++ 系统编程基础](docs/notes/00a_cpp_systems_foundations.md) | 内存对齐、伪共享、RAII、移动语义、无锁内存序与检错工具 |
| **L0-B** | [计算机体系结构与 Linux 基础](docs/notes/00b_arch_and_linux_os.md) | Cache 局部性、锁页内存（Pinned Memory）、`mmap`/`ioctl`、中断与轮询 |
| **L0-C** | [张量存储、浮点格式与算子数学](docs/notes/00c_math_tensor_and_fp.md) | Shape/Strides 视图、IEEE 754 浮点位宽、GEMM 与归一化算子分析 |
| **L0-D** | [SIMD 与 GPU 并行计算基础](docs/notes/00d_parallel_simd_and_gpu.md) | OpenMP/AVX2、SIMT 线程层级、合并访存、Bank 冲突与占用率 |
| **L0-E** | [Linux 库部署、C ABI 与多卡并行](docs/notes/00e_linux_deploy_abi_and_dist.md) | 静/动态库排错、`extern "C"` ABI 边界、DP/TP/PP 通信模型 |
| **L1** | [异构硬件与 Roofline 模型](docs/notes/01_hardware_and_roofline.md) | CPU/GPU/NPU 架构差异、存储层级带宽、Roofline 瓶颈判定 |
| **L2** | [Runtime 架构、调度与内存管理](docs/notes/02_runtime_and_memory.md) | RingBuffer/Doorbell/Fence 交互、缓存内存池、静态内存规划 |
| **L3** | [GEMM 优化、数据布局与量化](docs/notes/03_gemm_layout_and_quant.md) | 矩阵分块、双缓冲流水、RowMajor 与 FractalNZ、W8A8 与 W4A16 |
| **L4** | [大语言模型推理引擎](docs/notes/04_llm_inference_engine.md) | Transformer 瓶颈分布、Prefill 与 Decode、FlashAttention、Paged KV Cache |
| **L5** | [计算图 IR 与编译优化](docs/notes/05_graph_ir_and_compiler.md) | 算子融合/拆分、布局传播消除、指令 Lowering、MLIR/Triton/LLVM 分层 |
| **L6** | [软硬件协同调试与性能分析](docs/notes/06_codebug_and_profiling.md) | 精度排错决策树、性能排错决策树、Perfetto 时间线分析 |
| **参考** | [系统架构说明](docs/architecture.md) · [开发路线图](docs/roadmap.md) · [核心问题梳理](docs/interview_playbook.md) | 模块设计、阶段里程碑与典型系统设计问答 |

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
make foundations    # 运行 L0 基础硬件微基准（伪共享、Cache 局部性、浮点精度、GPU 合并访存与 Bank 冲突）
make demo           # 运行跨后端 GEMM 校验，导出 Perfetto Trace 与指令流日志至 outputs/
make bench          # 运行 LLM Prefill/Decode GEMM 基准并生成 Roofline 图至 outputs/
make clean-outputs  # 清理 outputs/ 下的运行产物（保留目录结构）
```
