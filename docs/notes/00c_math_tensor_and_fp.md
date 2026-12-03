# L0-C：张量存储原理、浮点格式与算子数学

核心目标：掌握多维张量的一维内存映射机制、IEEE 754 与低比特数据格式的数值边界，以及核心 AI 算子的计算量与访存量估算方法。

---

## 1. Tensor 存储本质：一维缓冲区 + `Shape` + `Strides`

多维张量在物理内存中以一维连续字节数组存储，通过 `Shape`（各维长度）、`Strides`（各维步长）和 `byte_offset`（起始偏移）定义逻辑视图：

```text
底层一维缓冲区（6 个元素）:  [ 0,  1,  2,  3,  4,  5 ]

【视图 1：原始矩阵 shape=[2, 3], strides=[3, 1]（内存连续 Contiguous）】
  元素 (r, c) 的线性索引 = r * 3 + c * 1
  第 0 行: [0, 1, 2]
  第 1 行: [3, 4, 5]

【视图 2：View([3, 2]) -> 零拷贝，仅更新 shape=[3, 2], strides=[2, 1]】
  底层数据不发生任何拷贝。

【视图 3：Transpose() -> 零拷贝，交换 shape=[3, 2], strides=[1, 3]（变为非连续）】
  按行读取时步长为 3；多数高性能算子在此情形下需要显式执行 Contiguous 重排。
```

---

## 2. 常见数据格式位级对比

浮点数由 **符号位（S）+ 指数位（E，决定动态范围）+ 尾数位（M，决定有效精度）** 组成：

```text
FP32 (32-bit): [S:1][  E: 8 bits  ][        M: 23 bits         ]  范围 ±3.4e38   | 高精度参考格式
BF16 (16-bit): [S:1][  E: 8 bits  ][ M: 7 ]                       范围 ±3.4e38   | 与 FP32 同动态范围，不易上溢
FP16 (16-bit): [S:1][ E:5 ][   M: 10 bits  ]                      范围 ±65504    | 尾数精度高于 BF16，但易上溢为 Inf
FP8  (E4M3)  : [S:1][E:4][M:3]                                    范围 ±448      | 侧重精度，常用于推理权重与激活
FP8  (E5M2)  : [S:1][E:5][M:2]                                    范围 ±57344    | 侧重范围，常用于梯度表示
INT8 (8-bit) : [S:1][  7 bits 整数  ]                             范围 -128~127  | 需配合 scale 与 INT32 累加器
INT4 (4-bit) : [ 每字节打包 2 个 4-bit 数值 ]                      范围 -8~7      | 用于权重量化以降低 HBM 读取带宽
```

**数值工程要点**：
1. **FP16 溢出防护**：FP16 最大正规数为 `65504`，Softmax 中当输入大于 `11` 时 $e^x$ 即会溢出为 `Inf`，因此必须采用安全形式 $\text{softmax}(x_i) = \frac{e^{x_i - \max(x)}}{\sum e^{x_j - \max(x)}}$。
2. **浮点加法非结合性**：不同归约顺序（如 CPU 顺序累加与 GPU/NPU 分块累加）会产生末位舍入差异，跨后端验证应使用绝对/相对误差、余弦相似度与信噪比判据。
3. **混合精度累加**：输入为 FP16/BF16/INT8 时，矩阵乘内部累加器通常保持 FP32 或 INT32 位宽，规约完成后再量化/截断写回。

---

## 3. 核心算子数学与计算量速查

| 算子 | 数学定义 | 计算量与访存特征 |
|---|---|---|
| **GEMM** | $C_{M\times N} = A_{M\times K} \cdot B_{K\times N}$ | 计算量 $2MNK$ FLOPs；最小访存量 $(MK + KN + MN)\cdot b$ Bytes |
| **Softmax** | $y_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}},\ m = \max(x)$ | 包含最大值与求和两阶段归约，属访存受限算子 |
| **RMSNorm** | $y = \frac{x}{\sqrt{\frac{1}{D}\sum x_i^2 + \epsilon}} \odot \gamma$ | 省去减均值步骤，常与上游残差加法融合 |
| **SiLU / SwiGLU** | $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$；$\text{SwiGLU} = \text{SiLU}(xW_1) \odot (xW_2)$ | 逐元素非线性变换，需通过算子融合减少中间写回 |
| **RoPE** | 相邻两维执行二维旋转：$(x_0\cos\theta - x_1\sin\theta,\ x_0\sin\theta + x_1\cos\theta)$ | 编码相对位置信息，支持原地（In-place）计算 |

### 算术强度估算示例

以隐藏维度 `D = 4096`、FP16 精度下 Decode 阶段（`M = 1`）的线性投影 `[1, 4096] × [4096, 4096]` 为例：
- 计算量：$2 \times 1 \times 4096 \times 4096 \approx 3.35 \times 10^7$ FLOPs
- 权重访存量：$4096 \times 4096 \times 2\text{ B} = 32\text{ MB}$
- 算术强度：$\text{AI} \approx \frac{2MNK}{2KN} = M = 1\text{ FLOP/B}$（典型带宽受限）
- 若采用 **W4A16**（每权重 0.5 字节），权重访存量降至 `8 MB`，算术强度提升至 `4 FLOP/B`，理论带宽受限耗时降低至约 1/4。

---

## 4. 代码对照与实验验证

- 位宽计算（含 `INT4` 打包）与步长推导：[types.cpp](../../src/core/types.cpp)
- 零拷贝 `Tensor::View()` 与连续性检测：[tensor.cpp](../../src/core/tensor.cpp)
- 数值一致性校验器：[verifier.cpp](../../src/debug/verifier.cpp)
- 浮点溢出与大数吞噬小数实测：运行 `make foundations` 查看 `[L0-C]` 指标
