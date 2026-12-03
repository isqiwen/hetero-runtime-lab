# L0-D 筑基：并行计算基础（CPU SIMD 与 GPU 执行模型）

> 一句话主旨：**CPU 靠 SIMD 一条指令算 8 个数；GPU 靠 32 线程锁步（Warp）+ 合并访存 + SharedMem 无冲突打满带宽。**

---

## 1. CPU 并行两板斧：多线程（OpenMP）+ SIMD 向量化（AVX2）

```text
【普通标量循环：1 条指令算 1 个 float】
  c[0] = a[0] * b[0]   (Cycle 1)
  c[1] = a[1] * b[1]   (Cycle 2)
  ...

【AVX2 SIMD（256-bit 寄存器）：1 条 FMA 指令同时算 8 个 float 乘加！】
  a: [a0 | a1 | a2 | a3 | a4 | a5 | a6 | a7]
   × [b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7]
   + [c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7]  ---> 1 条 _mm256_fmadd_ps 搞定 16 FLOPs！
```

- **OpenMP（核间并行）**：把矩阵的不同行分给 28 个 CPU 线程同时跑（见 `cpu_device.cpp` 中的 `#pragma omp parallel for`）。
- **SIMD（核内并行）**：每个核内部用 AVX2/FMA 指令一次算 8 个 FP32。两者叠加才是满血 CPU 算力。

---

## 2. GPU 执行层级一图看懂（SIMT 模型）

```mermaid
flowchart TD
    G["Grid (整个 Kernel 启动的任务网格)"]
    B0["Block (0,0)\n共享 1 块高速 Shared Memory\n只能块内 __syncthreads() 同步"]
    B1["Block (0,1)"]
    W0["Warp 0 (32 个线程)\n硬件最小调度单位，锁步执行同一条指令！"]
    W1["Warp 1 (32 个线程)"]
    T["Thread 0 .. Thread 31\n各自拥有私有 Registers 寄存器"]

    G --> B0
    G --> B1
    B0 --> W0
    B0 --> W1
    W0 --> T
```

---

## 3. GPU Kernel 性能三大基石（面试必考！）

### 基石 1：全局内存合并访存（Memory Coalescing）

同一 Warp 的 32 个线程同时读全局显存（HBM）：

```text
【好：合并访存 (Coalesced)】
  T0读[0], T1读[1], T2读[2], ..., T31读[31]  --> 地址连续 -> 合并为 1 次 128B 事务！

【差：跨步访存 (Strided)】
  T0读[0], T1读[1024], T2读[2048], ...       --> 地址分散 -> 拆成 32 次事务，带宽暴跌 10x+！
```

### 基石 2：Shared Memory Bank Conflict（存储体冲突）

Shared Memory 在硬件上被切成 **32 个独立 Bank（每 Bank 宽 4 字节）**，就像超市 32 个收银台：

```text
地址(float索引):  [0] [1] [2] ... [31]
对应 Bank 编号:    B0  B1  B2  ...  B31
下一行 [32..63]:   B0  B1  B2  ...  B31  <-- 索引 0 和 32 落在同一个 Bank 0！

【无冲突】：Warp 32 线程按行读 tile[y][0..31] -> 32 人去 32 个不同收银台 -> 1 周期搞定！
【32路冲突】：Warp 32 线程按列读 tile[0..31][0] -> 32 人全挤在 Bank 0 排队 -> 慢 32 倍！
【1 行代码神解法】：把 __shared__ float tile[32][32] 改成 tile[32][33]（加 1 列 Padding 错开 Bank！）
```

### 基石 3：分支分化（Warp Divergence）与占用率（Occupancy）

| 概念 | 发生了什么 | 怎么优化 |
|---|---|---|
| **Warp Divergence** | 同一个 Warp 内一半线程走 `if`，一半走 `else` -> 硬件只能 **先跑 `if`（屏蔽另一半），再跑 `else`**，耗时翻倍 | 让同一个 Warp 走同一分支，或用无分支算术替换 `if` |
| **Occupancy（占用率）** | 每个 SM 活跃 Warp 数 / 最大支持 Warp 数。GPU 靠切到其他活跃 Warp 来隐藏 HBM 延迟 | 单个线程用的 **寄存器或 SharedMem 太多** 会导致活跃 Block 数锐减，拖垮延迟隐藏 |

---

## 4. 从 GPU 平滑迁移到 NPU 思维

| GPU 概念 | 自研 NPU 对应概念 |
|---|---|
| Global Memory (VRAM) | 片外 HBM / DDR |
| Shared Memory (手动) | 片上 SRAM / Scratchpad (UB / L0) |
| Thread / Warp / Tensor Core | Vector 矢量核 / Cube 矩阵核 |
| `cp.async` + `__syncthreads()` | 片上异步 DMA + 硬件 `Fence` 同步 |

---

## 5. 对照本仓库代码

- CPU OpenMP 并行 GEMM：[cpu_device.cpp](../../src/backends/cpu/cpu_device.cpp)
- GPU `16x16` Shared Memory Tiled GEMM + `__syncthreads()`：[cuda_device.cu](../../src/backends/cuda/cuda_device.cu)
