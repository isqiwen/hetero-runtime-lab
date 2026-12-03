# 04. 并行计算基础：CPU SIMD 与 GPU 执行模型

核心目标：理解 CPU 向量化并行、GPU SIMT 线程层级以及决定异构算子性能的三大硬件约束（合并访存、Bank 冲突、占用率）。

---

## 1. CPU 并行层次：多线程（OpenMP）与向量化（SIMD）

```text
【标量指令：单条指令处理 1 个 FP32】
  c[0] = a[0] * b[0]   (Cycle 1)
  c[1] = a[1] * b[1]   (Cycle 2)

【AVX2 SIMD（256-bit 向量寄存器）：单条 FMA 指令并行处理 8 个 FP32】
  a: [a0 | a1 | a2 | a3 | a4 | a5 | a6 | a7]
   × [b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7]
   + [c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7]  ---> 单条 _mm256_fmadd_ps 完成 16 FLOPs
```

- **核间并行（OpenMP）**：将外层独立迭代分配至多个物理核心并行执行。
- **核内并行（SIMD）**：在单核心内利用宽向量寄存器并行执行多路浮点乘加，两者协同方能逼近 CPU 理论算力峰值。

---

## 2. GPU SIMT 执行模型

```mermaid
flowchart TD
    G["Grid (单次 Kernel 启动的全局任务网格)"]
    B0["`Block (0,0)
    共享片上 Shared Memory
    支持块内屏障同步 syncthreads`"]
    B1["Block (0,1)"]
    W0["`Warp 0 (32 个线程)
    硬件最小调度与执行单元，同周期执行相同指令`"]
    W1["Warp 1 (32 个线程)"]
    T["`Thread 0 .. Thread 31
    拥有独立私有寄存器 (Registers)`"]

    G --> B0
    G --> B1
    B0 --> W0
    B0 --> W1
    W0 --> T
```

---

## 3. GPU Kernel 性能三大关键约束

### 3.1 全局内存合并访存（Memory Coalescing）

同一 Warp 内 32 个线程同时发起全局内存读请求时，硬件会尝试将其合并为最少的缓存行事务：

```text
【合并访存 (Coalesced)】
  T0 读 [0], T1 读 [1], ..., T31 读 [31]     --> 连续 128B 地址，合并为 1 次内存事务。

【跨步访存 (Strided)】
  T0 读 [0], T1 读 [32], ..., T31 读 [992]   --> 地址分散，拆分为多次独立事务，有效带宽显著下降。
```

### 3.2 Shared Memory Bank 冲突（Bank Conflict）

GPU Shared Memory 在硬件上按 4 字节字宽划分为 **32 个独立存储体（Bank 0–31）**，同一周期内不同 Bank 可并行响应：

```text
数组下标 (float):  [0] [1] [2] ... [31]
所属 Bank 编号:     B0  B1  B2  ...  B31
下一行 [32..63]:    B0  B1  B2  ...  B31   <-- 下标 0 与 32 映射至同一 Bank 0

【无冲突访问】Warp 按行读取 tile[y][0..31] -> 32 个线程分别命中 B0..B31 -> 单周期并行完成。
【32 路冲突】Warp 按列读取 tile[0..31][0] -> 32 个线程同时命中 B0 -> 被硬件串行化为 32 次访问。
【Padding 消除】将 __shared__ float tile[32][32] 声明为 tile[32][33]，相邻行首元素错开 1 个 Bank。
```

### 3.3 分支分化（Warp Divergence）与占用率（Occupancy）

| 指标 | 硬件机制 | 优化策略 |
|---|---|---|
| **分支分化** | 同一 Warp 内线程走向不同条件分支时，硬件需串行执行两条路径并屏蔽非活跃线程 | 尽量使同一 Warp 内控制流一致，或以无分支算术替代细粒度条件判断 |
| **占用率（Occupancy）** | SM 上活跃 Warp 数与硬件上限之比；GPU 依靠快速切换活跃 Warp 隐藏全局访存延迟 | 控制单线程寄存器与每 Block 的 Shared Memory 用量，避免资源受限导致并发度过低 |

---

## 4. GPU 与自研 NPU 硬件概念映射

| GPU 概念 | 自研 NPU 对应概念 |
|---|---|
| Global Memory（显存） | 片外 HBM / DDR |
| Shared Memory（可编程片上存储） | 片上 Scratchpad SRAM（如 UB / L0） |
| Thread / Warp / Tensor Core | Vector 向量单元 / Cube 矩阵单元 |
| `cp.async` + `__syncthreads()` | 片上异步 DMA + 硬件 Fence 同步原语 |

---

## 5. 代码对照与实验验证

- CPU OpenMP 并行实现：[cpu_device.cpp](../../src/backends/cpu/cpu_device.cpp)
- GPU `16x16` Shared Memory 分块 GEMM：[cuda_device.cu](../../src/backends/cuda/cuda_device.cu)
- 合并访存与 Bank 冲突实机对比：运行 `make foundations` 查看 `Exp 4` 与 `Exp 5` 指标
