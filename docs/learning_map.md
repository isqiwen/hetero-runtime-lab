# 知识体系导图（L0 至 L6）

本导图按由浅入深的顺序组织异构计算 Runtime 领域的核心知识模块，并与本仓库代码和微基准建立一一对应关系。

---

## 1. 七阶知识演进路径

```mermaid
flowchart LR
    L0["L0 底层基础 (5篇+实测)\nC++ / OS / 张量 / 并行 / ABI"]
    L1["L1 硬件与 Roofline\nCPU/GPU/NPU\n算力墙与内存墙"]
    L2["L2 运行时核心\n内存池与静态规划\nRingBuffer 与 Fence"]
    L3["L3 算子与量化\nGEMM 与双缓冲\nFractalNZ 与 W4A16"]
    L4["L4 LLM 推理引擎\nPrefill 与 Decode\nFlashAttn 与 PagedKV"]
    L5["L5 图编译与工具链\nGraph IR 与优化 Pass\nMLIR / Triton / LLVM"]
    L6["L6 协同调试与剖析\nGolden Diff 与 Perfetto\n异常定位决策树"]

    L0 --> L1 --> L2 --> L3 --> L4 --> L5 --> L6
```

---

## 2. 阶段清单与代码索引

### 第一部分：L0 底层基础

| 编号 | 文档 | 核心知识点 | 对应代码与实验 |
|---|---|---|---|
| **L0-A** | [现代 C++ 系统编程基础](notes/00a_cpp_systems_foundations.md) | 1. 内存对齐与 64B 伪共享<br>2. RAII、移动语义与智能指针开销<br>3. 无锁队列 `acquire`/`release` 内存序 | `tensor.{hpp,cpp}`、`bench_foundations`、`CMakePresets.json(asan)` |
| **L0-B** | [计算机体系结构与 Linux 基础](notes/00b_arch_and_linux_os.md) | 1. Cache Line 与空间/时间局部性<br>2. 虚拟内存与锁页内存（Pinned Memory）<br>3. `ioctl`/`mmap` 通信与中断/轮询权衡 | `cpu_device.cpp`、`sim_npu_device.cpp`、`bench_foundations` |
| **L0-C** | [张量存储、浮点格式与算子数学](notes/00c_math_tensor_and_fp.md) | 1. 一维连续存储与 `Shape`/`Strides` 视图<br>2. FP32/BF16/FP16/FP8/INT8 位宽与溢出<br>3. GEMM $2MNK$ 估算与归一化算子公式 | `types.cpp`、`tensor.cpp`、`verifier.cpp`、`bench_foundations` |
| **L0-D** | [SIMD 与 GPU 并行计算基础](notes/00d_parallel_simd_and_gpu.md) | 1. OpenMP 核间并行与 AVX2 SIMD<br>2. GPU `Grid -> Block -> Warp(32) -> Thread`<br>3. 合并访存、SharedMem Bank 冲突与占用率 | `cpu_device.cpp`、`cuda_device.cu`、`bench_foundations_cuda.cu` |
| **L0-E** | [Linux 库部署、C ABI 与多卡并行](notes/00e_linux_deploy_abi_and_dist.md) | 1. `.a`/`.so` 链接与 `ldd`/`nm`/`RPATH` 排错<br>2. `extern "C"` 不透明句柄与 ABI 稳定性<br>3. 多卡 DP/TP/PP 并行与通信计算重叠 | `CMakeLists.txt`、`Makefile`、`.github/workflows/ci.yml` |

### 第二部分：L1 至 L6 领域进阶

| 编号 | 文档 | 核心知识点 | 对应代码与里程碑 |
|---|---|---|---|
| **L1** | [异构硬件与 Roofline 模型](notes/01_hardware_and_roofline.md) | 1. GPU 隐式缓存与 NPU 显式 SRAM 差异<br>2. PCIe/HBM/SRAM 带宽层级<br>3. Roofline 算术强度与瓶颈判定 | `hrl_cli`、`bench_gemm`、`plot_roofline.py` |
| **L2** | [Runtime 架构、调度与内存管理](notes/02_runtime_and_memory.md) | 1. RingBuffer、Doorbell 与 Fence 协同流程<br>2. 缓存内存池与异步延迟释放机制<br>3. 静态内存规划（生命周期区间复用） | `src/hal/`、`src/backends/sim_npu/`、[M1] `src/runtime/` |
| **L3** | [GEMM 优化、数据布局与量化](notes/03_gemm_layout_and_quant.md) | 1. 分块复用与 Ping/Pong 双缓冲流水<br>2. `RowMajor` 与 `FractalNZ` 布局权衡<br>3. `W8A8` 与 `W4A16`/`W8A16` 量化原理 | `src/backends/`、[M2] `src/kernels/` |
| **L4** | [大语言模型推理引擎](notes/04_llm_inference_engine.md) | 1. Prefill（算力受限）与 Decode（带宽受限）<br>2. FlashAttention 片上 Online Softmax<br>3. Paged KV Cache 分页内存管理 | `bench_gemm`、[M4] `workloads/tiny_llm/` |
| **L5** | [计算图 IR 与编译优化](notes/05_graph_ir_and_compiler.md) | 1. 算子融合、SRAM 拆分与布局传播消除<br>2. 图 IR 到硬件指令流的 Lowering 流程<br>3. XLA/TVM/MLIR/Triton/LLVM 分层定位 | [M3] `src/ir/`、`src/compiler/`、`labs/compiler_ecosystem/` |
| **L6** | [软硬件协同调试与性能分析](notes/06_codebug_and_profiling.md) | 1. 精度异常的二分定位与 5 类硬件根因<br>2. Perfetto 时间线识别 Launch/Bubble 瓶颈<br>3. Golden Diff 指标判据 | `src/debug/`、`src/profiler/`、`inspect_trace.py` |

---

## 3. 建议学习闭环

```mermaid
flowchart TD
    A["1. 阅读对应阶段图解文档\n掌握核心概念、图表与公式"] --> B["2. 对照仓库源码并运行实验\n执行 make foundations / demo / bench"]
    B --> C["3. 复盘量化指标\n结合 Roofline 图与 Perfetto Trace 总结规律"]
    C --> D["4. 进入下一阶段或开展对应里程碑编码"]
```

---

## 4. 关联文档

- 系统架构说明：[architecture.md](architecture.md)
- 开发路线图：[roadmap.md](roadmap.md)
- 核心系统设计问答：[interview_playbook.md](interview_playbook.md)
- 架构决策记录：[adr/0001-layered-hal-and-sim-npu.md](adr/0001-layered-hal-and-sim-npu.md)
- 运行产物目录规范：[../outputs/README.md](../outputs/README.md)
