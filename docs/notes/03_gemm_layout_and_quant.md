# L3 核心算子：GEMM、双缓冲、数据布局与量化

> 一句话主旨：**算子优化的核心只有两招——让数据在片上多复用（Tiling/Layout），让搬运和计算同时跑（Double Buffer），或者干脆少搬点字节（Quantization）。**

---

## 1. GEMM 优化阶梯图（通用矩阵乘 $C = A \times B$）

```mermaid
flowchart LR
    S0["V0 Naive\ni-j-k 跳跃读 B\nCache 命中极低"]
    S1["V1 Loop Reorder\ni-k-j 连续读 B/C\n顺序访存提速 3-5x"]
    S2["V2 SRAM/Cache Tiling\n按 Tm×Tn×Tk 切块\n数据复用提升 K 倍"]
    S3["V3 寄存器微块 + 向量化\nAVX2/FMA 或 float4 + Micro-Tile"]
    S4["V4 硬件矩阵核 + 双缓冲\nCube/Tensor Core + Ping/Pong 隐藏搬运"]

    S0 --> S1 --> S2 --> S3 --> S4
```

### 为什么 Tiling（分块）能省带宽？

把 `A[Tm, Tk]` 和 `B[Tk, Tn]` 搬进片上 SRAM 后，计算量是 $2 \cdot T_m T_n T_k$，而搬运量只是 $(T_m T_k + T_k T_n)$。
**块越大（在 SRAM 装得下的前提下），每个搬进来的数字被重复乘加的次数越多！**

---

## 2. 乒乓双缓冲（Double Buffering）一图秒懂

把片上 SRAM 劈成两半（**Ping 缓冲区** + **Pong 缓冲区**），DMA 和 Cube 像流水线一样错开干活：

```text
【无双缓冲（串行干等）】
DMA : [Load T0]          [Load T1]          [Load T2]
Cube:          [Calc T0]          [Calc T1]          [Calc T2]
                                                        ▲ 总耗时 = DMA + Cube（大量气泡！）

【开启双缓冲（Ping/Pong 重叠）】
DMA : [Load T0->Ping][Load T1->Pong][Load T2->Ping][Load T3->Pong]
Cube:                [Calc Ping T0 ][Calc Pong T1 ][Calc Ping T2 ][Calc Pong T3]
                                                                    ▲ 总耗时 ≈ max(DMA, Cube)！
```

**核心权衡（面试加分点）**：
- 双缓冲需要 **2 倍输入 SRAM 空间**，导致单块 Tile 变小；
- 如果单块过小反而拉低算术强度，就需要评估“大 Tile 单缓冲 vs 小 Tile 双缓冲”的净收益。

---

## 3. 数据布局（Data Layout）：为什么 NPU 喜欢 `FractalNZ`？

硬件矩阵计算单元（如 `16x16` Cube）一次吃进去的是一个小方阵，而不是一整行长向量：

```text
【RowMajor 行主序 (M=32, K=32)】               【FractalNZ 分形块 (按 16x16 切块连续存放)】
第 0 行: [0, 1, ..., 15 | 16, ..., 31]          Block(0,0): 16x16 连续 256 个元素 (1 次 Burst 读完!)
第 1 行: [32, ...                     ]          Block(1,0): 16x16 连续 256 个元素
...                                             Block(0,1): 16x16 连续 256 个元素
问题：读 1 个 16x16 小块要跳 16 次 stride！        Block(1,1): 16x16 连续 256 个元素
```

| 布局 | 连续性特点 | 适用算子 / 引擎 |
|---|---|---|
| `RowMajor` (`ND`) | 按行连续，最直观 | Host CPU、Vector 逐元素算子 |
| `NCHW` / `NHWC` | 图像/通道维排布 | Conv / Tensor Core (NHWC 更利通道向量化) |
| `FractalNZ` / `Blocked` | 按硬件 `16x16` Tile 连续存放 | **NPU Cube 矩阵引擎**，消除跨行跳跃与 SRAM Bank Conflict |

> 注意：布局转换（`Repack`）本身要花 DMA 带宽，**权重可离线编译期重排（零运行开销）**，激活值则靠编译器全局传播尽量少转。

---

## 4. 量化（Quantization）：用更少 Bit 换算力与带宽

对称量化公式一句话：$x \approx s \cdot q$（实数 = 缩放因子 `scale` × 低比特整数 `q`）。

| 方案 | 权重精度 | 激活精度 | 累加器 | 主攻瓶颈 | 典型 LLM 场景 |
|---|---|---|---|---|---|
| **FP16 / BF16** | 16-bit | 16-bit | FP32 | 基线精度（BF16 动态范围更大不易溢出） | 训练 & 通用推理 |
| **W8A8 (INT8)** | INT8 | INT8 | **INT32** | **计算算力翻倍**（INT8 Cube 吞吐 = 2x FP16） | **Prefill** / 大 Batch 吞吐 |
| **W8A16 / W4A16** | INT8 / INT4 | FP16 | FP32 | **显存带宽减半 / 降为 1/4**（片上融合反量化） | **Decode (`M=1`)**（最常用！） |

**避坑 3 要点**：
1. **Per-Tensor vs Per-Channel / Group-wise**：权重至少做 Per-Channel 或 Group=128 量化，否则异常值（Outlier）会毁掉整层精度。
2. **累加器防溢出**：INT8×INT8 必须用 **INT32** 累加，FP16×FP16 用 **FP32** 累加。
3. **融合反量化**：`W4A16` 绝不能先把 INT4 解压写回 HBM 再做 GEMM（白省带宽），必须 **DMA 搬 INT4 到 SRAM -> 寄存器现场解包成 FP16 -> 立刻乘加**。

---

## 5. 本仓库动手验证

- 看 `SimNPU` 双缓冲重叠加速效果：[sim_npu_device.cpp](../../src/backends/sim_npu/sim_npu_device.cpp)（对比 `enable_double_buffer = true / false` 的 `Sim Cycles` 与 `Overlap %`）。
- 下一步实战（Milestone 2）：见 [src/kernels/README.md](../../src/kernels/README.md)。
