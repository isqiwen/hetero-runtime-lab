# 学习全景图：从底层基础（L0）到 AI 芯片 Runtime 实战（L6）

> 原则：**先打牢 L0 地基（C++ / OS / 数学 / 并行），再循序深入 L1–L6（硬件 -> Runtime -> 算子 -> LLM -> 编译器 -> 排错）**。每关均有图解笔记 + 本仓库可运行代码。

---

## 1. 七阶成长路线图（L0 筑基 -> L6 实战）

```mermaid
flowchart LR
    L0["L0 筑基地基 (5篇+实测)\nC++/OS/张量/并行/ABI"]
    L1["L1 硬件与 Roofline\nCPU/GPU/NPU\n算力墙/内存墙"]
    L2["L2 Runtime 骨架\n内存池 + 静态规划\nRingBuffer + Fence"]
    L3["L3 算子与量化\nGEMM + 双缓冲\nFractalNZ + W4A16"]
    L4["L4 LLM 推理引擎\nPrefill/Decode\nFlashAttn + PagedKV"]
    L5["L5 图编译与工具链\nGraph IR + 融合/拆分\nMLIR/Triton 定位"]
    L6["L6 软硬件协同调试\nGolden Diff + Perfetto\nBring-up 排错树"]

    L0 --> L1 --> L2 --> L3 --> L4 --> L5 --> L6
```

---

## 2. 完整阶梯学习表（读什么 + 懂什么 + 对应代码）

### 第一阶段：L0 筑基篇（基础打牢固，后续不发懵）

| 阶段 | 图解笔记（按顺序读） | 必须吃透的 3 个硬核基础 | 对应本仓库真代码 |
|---|---|---|---|
| **L0-A** | [00a_cpp_systems_foundations.md](notes/00a_cpp_systems_foundations.md) | 1. 内存对齐与伪共享（64B/256B）<br>2. RAII / Move / 智能指针选型<br>3. 无锁 RingBuffer 的 `acquire/release` 内存序 | `tensor.{hpp,cpp}`、`sim_npu_device.cpp`、`CMakePresets.json(asan)` |
| **L0-B** | [00b_arch_and_linux_os.md](notes/00b_arch_and_linux_os.md) | 1. Cache Line 与空间/时间局部性<br>2. 虚拟内存与 **Pinned 锁页内存**（DMA 零中转）<br>3. `ioctl` vs `mmap` 门铃 & 中断 vs 轮询 | `cpu_device.cpp`、`sim_npu_device.cpp` |
| **L0-C** | [00c_math_tensor_and_fp.md](notes/00c_math_tensor_and_fp.md) | 1. Tensor 一维内存 + `Shape`/`Strides` 零拷贝<br>2. FP32 / FP16 / BF16 / FP8 / INT8 位宽与溢出<br>3. GEMM $2MNK$ 心算与 Softmax/RMSNorm 公式 | `types.cpp`、`tensor.cpp`、`verifier.cpp` |
| **L0-D** | [00d_parallel_simd_and_gpu.md](notes/00d_parallel_simd_and_gpu.md) | 1. CPU OpenMP + AVX2 SIMD 向量化<br>2. GPU `Grid -> Block -> Warp(32) -> Thread`<br>3. **合并访存 / Bank Conflict / Occupancy** | `cpu_device.cpp`、`cuda_device.cu`、`bench_foundations` |
| **L0-E** | [00e_linux_deploy_abi_and_dist.md](notes/00e_linux_deploy_abi_and_dist.md) | 1. `.a`/`.so` 与 `ldd`/`nm`/`RPATH` 排错<br>2. **为何芯片 SDK 对外必须用 `extern "C"` ABI**<br>3. 多卡 DP / TP / PP 与通信计算重叠 | `CMakeLists.txt`、`Makefile`、`.github/workflows/ci.yml` |

### 第二阶段：L1 -> L6 领域进阶与实战篇

| 阶段 | 图解笔记（按顺序读） | 核心要懂的 3 件事 | 对应仓库代码 / 里程碑 |
|---|---|---|---|
| **L1 硬件** | [01_hardware_and_roofline.md](notes/01_hardware_and_roofline.md) | 1. GPU 隐式缓存 vs NPU 显式 SRAM<br>2. PCIe/HBM/SRAM 带宽数量级<br>3. 10 秒看懂 Roofline 拐点 | `hrl_cli`、`bench_gemm`、`plot_roofline.py` |
| **L2 核心** | [02_runtime_and_memory.md](notes/02_runtime_and_memory.md) | 1. RingBuffer / Doorbell / Fence 交互<br>2. 内存池与异步延迟释放（Deferred Free）<br>3. 静态内存规划（Liveness 区间复用） | `src/hal/`、`src/backends/sim_npu/`、[M1] `src/runtime/` |
| **L3 算子** | [03_gemm_layout_and_quant.md](notes/03_gemm_layout_and_quant.md) | 1. GEMM 分块与乒乓双缓冲甘特图<br>2. RowMajor vs `FractalNZ` 布局<br>3. `W8A8` vs `W4A16` 量化取舍 | `src/backends/`、[M2] `src/kernels/` |
| **L4 LLM** | [04_llm_inference_engine.md](notes/04_llm_inference_engine.md) | 1. Prefill（算力墙）vs Decode（带宽墙）<br>2. FlashAttention 如何砍掉 $O(N^2)$ 读写<br>3. Paged KV Cache 类比 OS 分页消碎片 | `bench_gemm`、[M4] `workloads/tiny_llm/` |
| **L5 编译** | [05_graph_ir_and_compiler.md](notes/05_graph_ir_and_compiler.md) | 1. 算子融合/拆分与布局消除<br>2. Graph IR 如何 Lower 成硬件指令流<br>3. LLVM / MLIR / TVM / XLA / Triton 定位 | [M3] `src/ir/`、`src/compiler/`、`labs/compiler_ecosystem/` |
| **L6 排错** | [06_codebug_and_profiling.md](notes/06_codebug_and_profiling.md) | 1. 精度不对：二分 + Golden Diff + 查指令<br>2. 性能不达标：Perfetto 找空隙 + Roofline<br>3. Bring-up 5 大常见硬件坑 | `src/debug/`、`src/profiler/`、`inspect_trace.py` |

---

## 3. 每天 1 小时推荐节奏（理论 + 动手闭环）

```mermaid
flowchart TD
    A["15 分钟：看 1 篇图解笔记\n吃透里面的图与速查表"] --> B["30 分钟：对照仓库代码阅读 / 动手改写\n跑 CTest 与 Benchmark"]
    B --> C["15 分钟：看图复盘\nPerfetto Trace / Roofline 图 + 尝试口述给面试官"]
    C --> D["打卡进入下一关"]
```

---

## 4. 全仓库核心文档索引

- 整体架构一图看懂：[architecture.md](architecture.md)
- 4 周冲刺 & 长期路线：[roadmap.md](roadmap.md)
- 图解高频面试题库：[interview_playbook.md](interview_playbook.md)
- 架构选型记录：[adr/0001-layered-hal-and-sim-npu.md](adr/0001-layered-hal-and-sim-npu.md)
- 统一产物目录规范：[../outputs/README.md](../outputs/README.md)
