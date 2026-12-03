# hetero-runtime-lab

> **异构算力芯片 Runtime & 工具链实战实验室**：集 **C++20 底层 Runtime、虚拟 NPU 仿真器、CUDA 实机后端、图优化与协同调试** 于一体，兼顾面试实战与长期深耕。

---

## 一图看懂系统架构

```mermaid
flowchart TD
    WL["上层负载：Tiny-LLM (Prefill/Decode + KV Cache) & hrl_cli"]
    IR["图编译层：Graph IR -> 融合 / SRAM 拆分 / 布局优化 / 量化 / 指令 Lowering"]
    RT["Runtime 核心：内存池 / 静态内存规划 / 异步 Stream & RingBuffer 调度"]
    HAL["统一硬件抽象 HAL：Tensor / Buffer / CommandPacket / Sync"]
    CPU["CPU 后端\nGolden 精度基准"]
    CUDA["CUDA 后端\nRTX 4060 Ti 实机"]
    NPU["SimNPU 后端\nHBM-SRAM + DMA/Cube 仿真"]
    DBG["观测与协同调试：Perfetto Trace / Roofline 图 / Golden Diff"]

    WL --> IR --> RT --> HAL
    HAL --> CPU
    HAL --> CUDA
    HAL --> NPU
    CPU -. 精度比对 .-> DBG
    CUDA -. 实机数据 .-> DBG
    NPU -. 指令与周期 .-> DBG
```

---

## 学习与备考入口（按 L0 筑基 -> L6 实战顺序阅读）

| 入口 | 内容 | 阶段 |
|---|---|---|
| **[学习全景图](docs/learning_map.md)** | **L0 -> L6 七阶图解学习总表** | **第 1 天先看这里** |
| **[L0-A C++ 底层内功](docs/notes/00a_cpp_systems_foundations.md)** | 对齐/伪共享、RAII/Move、无锁内存序、ASan | L0 筑基 |
| **[L0-B 体系结构与 Linux](docs/notes/00b_arch_and_linux_os.md)** | Cache 局部性、Pinned 锁页内存、`mmap`/`ioctl`、轮询 vs 中断 | L0 筑基 |
| **[L0-C 张量、浮点与数学](docs/notes/00c_math_tensor_and_fp.md)** | Shape/Stride 零拷贝、FP32/FP16/BF16/INT8 位宽、GEMM 心算 | L0 筑基 |
| **[L0-D SIMD 与 GPU 并行](docs/notes/00d_parallel_simd_and_gpu.md)** | AVX2/OpenMP、Warp 模型、合并访存、Bank Conflict、Occupancy | L0 筑基 |
| **[L0-E Linux 部署、C ABI 与多卡](docs/notes/00e_linux_deploy_abi_and_dist.md)** | `.so`/`.a`、`ldd`/`nm`、`extern "C"` ABI 边界、DP/TP/PP | L0 筑基 |
| **[L1 硬件与 Roofline](docs/notes/01_hardware_and_roofline.md)** | CPU/GPU/NPU 差异、存储层级、性能瓶颈直觉 | L1 进阶 |
| **[L2 Runtime 与内存调度](docs/notes/02_runtime_and_memory.md)** | RingBuffer、Fence、内存池、静态内存规划 | L2 核心 |
| **[L3 GEMM、布局与量化](docs/notes/03_gemm_layout_and_quant.md)** | 分块、乒乓双缓冲、FractalNZ、W8A8/W4A16 | L3 算子 |
| **[L4 LLM 推理引擎](docs/notes/04_llm_inference_engine.md)** | Prefill vs Decode、FlashAttention、Paged KV | L4 负载 |
| **[L5 图 IR 与编译器](docs/notes/05_graph_ir_and_compiler.md)** | 融合/拆分/布局消除、Lowering、MLIR/Triton | L5 编译 |
| **[L6 协同调试与 Profiling](docs/notes/06_codebug_and_profiling.md)** | 精度排错决策树、Perfetto 读图、Bring-up 清单 | L6 实战 |
| **[图解面试手册](docs/interview_playbook.md)** | 高频追问 1 图 + 3 要点速查 | 考前冲刺 |
| **[双轨演进路线图](docs/roadmap.md)** | 4 周冲刺里程碑 + 长期深耕规划 | 编码指南 |

---

## 目录速览

| 目录 | 职责 | 当前阶段 |
|---|---|---|
| `include/hrl/` & `src/core/`, `src/hal/` | Tensor、Buffer、Layout、统一设备接口、CommandPacket | v0.1 已完成 |
| `src/backends/{cpu,sim_npu,cuda}/` | CPU Golden、虚拟 NPU（DMA+Cube 双缓冲）、CUDA 实机 | v0.1 已完成 |
| `src/profiler/` & `src/debug/` | Perfetto JSON 导出、Golden 数值校验器 | v0.1 已完成 |
| `workloads/cli/` & `benchmarks/` & `tools/` | `hrl_cli`、LLM GEMM 基准、Roofline/Trace 分析脚本 | v0.1 已完成 |
| [`outputs/`](outputs/README.md) | 统一运行产物归档（`traces/`、`benchmarks/`、`plots/`、`dumps/`、`ir/`），不进 Git | v0.1 已完成 |
| `src/runtime/` | Caching Allocator、静态内存规划、多 Stream 调度 | M1 规划中 |
| `src/kernels/` | GEMM 多级优化、RMSNorm/RoPE/FlashAttn、量化内核 | M2 规划中 |
| `src/ir/` & `src/compiler/` | SSA Graph IR 与 PassManager | M3 规划中 |
| `workloads/tiny_llm/` | Llama/Qwen 极简推理 + Paged KV Cache | M4 规划中 |
| `labs/compiler_ecosystem/` | MLIR / Triton / LLVM 独立实验区 | M5+ 加分项 |

---

## 30 秒快速跑通

> 所有运行产物自动归档至 [`outputs/`](outputs/README.md) 对应子目录，不污染根目录。默认使用 `PRESET=cuda-release`（无 GPU 加 `PRESET=release`）。

```bash
make test           # 编译 + 运行全部单元与跨后端一致性测试（make asan 可开内存检错）
make foundations    # 实测 L0 地基：伪共享 / Cache 局部性 / 浮点溢出 / CUDA 合并访存与 Bank 冲突
make demo           # 跨后端 GEMM 校验 + 导出 Perfetto Trace 与指令流 -> outputs/
make bench          # LLM Decode vs Prefill 基准 + 生成 Roofline 图 -> outputs/
make clean-outputs  # 一键清空 outputs/ 下的运行产物（保留目录结构）
```
