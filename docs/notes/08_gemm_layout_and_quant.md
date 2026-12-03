# 08. 核心算子优化：GEMM、双缓冲、数据布局与量化

核心目标：掌握矩阵乘（GEMM）的多级优化路径、片上双缓冲流水线原理、面向矩阵硬件的数据布局设计以及低比特量化权衡。

---

## 1. GEMM 优化演进路径（$C_{M\times N} = A_{M\times K} \cdot B_{K\times N}$）

```mermaid
flowchart LR
    S0["`V0 Naive
    i-j-k 跨步读取 B
    缓存命中率低`"]
    S1["`V1 循环重排
    i-k-j 连续读取 B 与 C
    提升空间局部性`"]
    S2["`V2 SRAM / Cache 分块
    按 Tm×Tn×Tk 分块
    提升数据片上复用`"]
    S3["`V3 寄存器微块与向量化
    AVX2/FMA 或 float4
    减少片上访存指令`"]
    S4["`V4 硬件矩阵核与双缓冲
    Cube / Tensor Core
    重叠 DMA 与计算`"]

    S0 --> S1 --> S2 --> S3 --> S4
```

### 分块（Tiling）提高算术强度的本质

将子块 `A[Tm, Tk]` 与 `B[Tk, Tn]` 载入片上 SRAM 后，子块计算量为 $2 T_m T_n T_k$，而 HBM 搬运量仅为 $(T_m T_k + T_k T_n)$ 对应字节数。在片上容量允许范围内，增大分块尺寸可显著提升每个载入元素的平均乘加复用次数。

---

## 2. 乒乓双缓冲（Double Buffering）流水线

将片上输入缓冲区均分为 **Ping** 与 **Pong** 两份，使片上 DMA 预取下一块数据与 Cube 计算当前块并行推进：

```text
【单缓冲（DMA 与计算串行）】
DMA : [Load T0]          [Load T1]          [Load T2]
Cube:          [Calc T0]          [Calc T1]          [Calc T2]
                                                        ▲ 总周期 = DMA + Cube

【双缓冲（Ping / Pong 流水重叠）】
DMA : [Load T0->Ping][Load T1->Pong][Load T2->Ping][Load T3->Pong]
Cube:                [Calc Ping T0 ][Calc Pong T1 ][Calc Ping T2 ][Calc Pong T3]
                                                                    ▲ 总周期 ≈ max(DMA, Cube)
```

**容量与并行度权衡**：
- 双缓冲需要双倍输入 SRAM 空间，可能会压缩单块 Tile 尺寸。
- 若缩小 Tile 导致外层重复读取 HBM 增幅超过重叠收益，需综合代价模型在“大 Tile 单缓冲”与“小 Tile 双缓冲”间取舍。

---

## 3. 数据布局（Data Layout）：`RowMajor` 与 `FractalNZ`

硬件矩阵计算单元（如 `16x16` Cube）以二维子块为基本输入粒度：

```text
【RowMajor 行主序 (M=32, K=32)】               【FractalNZ 分形块（按 16x16 连续存储）】
第 0 行: [0, 1, ..., 15 | 16, ..., 31]          Block(0,0): 16x16 连续 256 个元素（单次 Burst 读取）
第 1 行: [32, ...                     ]          Block(1,0): 16x16 连续 256 个元素
...                                             Block(0,1): 16x16 连续 256 个元素
特征：读取单个 16x16 块需 16 次非连续跨行访存      Block(1,1): 16x16 连续 256 个元素
```

| 布局 | 内存连续特征 | 典型适用场景 |
|---|---|---|
| `RowMajor`（`ND`） | 按行连续存储 | Host CPU、Vector 逐元素与归约算子 |
| `NCHW` / `NHWC` | 面向四维特征图，NHWC 利于通道维向量化 | 卷积与 Tensor Core 图像类算子 |
| `FractalNZ` / `Blocked` | 按硬件 `16x16` 子块连续排列 | NPU Cube 矩阵计算单元，减少非连续搬运与 SRAM Bank 冲突 |

- 常量权重的布局重排在编译期离线完成（无运行期开销）；激活张量则依靠编译器布局传播尽量减少运行期转换次数。

---

## 4. 低比特量化（Quantization）方案对比

对称线性量化表示为 $x \approx s \cdot q$（实数值由缩放因子 `scale` 与低比特整数 `q` 重构）：

| 方案 | 权重精度 | 激活精度 | 累加器位宽 | 核心优化目标 | 典型适用阶段 |
|---|---|---|---|---|---|
| **FP16 / BF16** | 16-bit | 16-bit | FP32 | 基线精度（BF16 动态范围与 FP32 一致） | 训练及通用推理 |
| **W8A8（INT8）** | INT8 | INT8 | INT32 | 提升整数矩阵计算峰值吞吐 | Prefill 及大 Batch 场景 |
| **W8A16 / W4A16** | INT8 / INT4 | FP16 | FP32 | 降低 2x–4x 权重 HBM 读取带宽 | Decode（`M=1`）带宽受限场景 |

**工程实现要点**：
1. **量化粒度**：权重通常采用 Per-Channel 或 Group-wise（如 Group Size = 128）量化以控制异常值引起的精度损失。
2. **累加器防溢出**：INT8 乘加必须使用 INT32 累加器，FP16 乘加使用 FP32 累加器。
3. **融合反量化**：`W4A16` 需在片上完成反量化并与矩阵乘融合，避免将解压后的 FP16 权重写回 HBM。

---

## 5. 仓库代码映射

- `SimNPU` 双缓冲开关与重叠率计算：[sim_npu_device.cpp](../../src/backends/sim_npu/sim_npu_device.cpp)
- Milestone 2 算子规划：[src/kernels/README.md](../../src/kernels/README.md)
