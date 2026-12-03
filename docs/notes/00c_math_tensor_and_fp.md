# L0-C 筑基：张量内存原理、浮点位宽与算子数学

> 一句话主旨：**所有多维 Tensor 在内存里都是一维数组；所有精度 Bug 追到底都是位宽、指数范围或累加顺序。**

---

## 1. Tensor 的本质：一维内存 + `Shape` + `Strides`

`Tensor` 并不存“三维立方体”，只存 **一块连续字节 + 形状 `Shape` + 步长 `Strides` + 偏移 `offset`**：

```text
物理内存（一维连续 6 个数）:  [ 0,  1,  2,  3,  4,  5 ]

【视图 1：原始矩阵 shape=[2, 3], strides=[3, 1]（连续 Contiguous）】
  元素 (r, c) 的地址 = base + r * 3 + c * 1
  第0行: [0, 1, 2]
  第1行: [3, 4, 5]

【视图 2：View([3, 2]) -> 零拷贝！仅改 shape=[3, 2], strides=[2, 1]】
  内存 1 字节没动，直接重解释！

【视图 3：Transpose() -> 零拷贝！仅交换 shape=[3, 2], strides=[1, 3]（变成非连续！）】
  此时沿行遍历要按步长 3 跳着读 -> 很多高性能 Kernel 会要求先做一次 Contiguous 重排！
```

---

## 2. 浮点数格式一图秒懂（为什么 FP16 易溢出而 BF16 不怕？）

浮点数由三段比特拼成：**符号位（S）+ 指数位（E，决定表示范围）+ 尾数位（M，决定小数精度）**。

```text
FP32 (32-bit): [S:1][  E: 8 bits  ][        M: 23 bits         ]  范围 ±3.4e38   | 精度极高
BF16 (16-bit): [S:1][  E: 8 bits  ][ M: 7 ]                       范围 ±3.4e38   | 与 FP32 同范围，不易溢出！
FP16 (16-bit): [S:1][ E:5 ][   M: 10 bits  ]                      范围 ±65504    | 精度比 BF16 高，但极易上溢成 Inf！
FP8  (E4M3)  : [S:1][E:4][M:3]                                    范围 ±448      | 推理权重/激活（重精度）
FP8  (E5M2)  : [S:1][E:5][M:2]                                    范围 ±57344    | 梯度（重动态范围）
INT8 (8-bit) : [S:1][  7 bits 整数  ]                             范围 -128~127  | 靠 scale 缩放，必须配 INT32 累加！
INT4 (4-bit) : [ 2 个数打包进 1 字节 ]                             范围 -8~7      | LLM Decode 减 4x 权重带宽神器
```

**3 条实战铁律**：
1. **FP16 超过 `65504` 就变 `Inf`**：Softmax 的 $e^x$ 在 $x > 11$ 时就会在 FP16 下爆掉 -> **必须先减最大值** $\text{softmax}(x_i) = \frac{e^{x_i - \max(x)}}{\sum e^{x_j - \max(x)}}$！
2. **浮点加法不满足结合律**：`(a + b) + c` 与 `a + (b + c)` 末位不同，因此 CPU、SimNPU、CUDA 的 FP32 结果允许 `1e-5` 级微小差异（不能用 `==` 判等，要用 `GoldenVerifier`！）。
3. **混合精度累加**：输入是 FP16/BF16/INT8，片上累加器一律用 **FP32 / INT32**，算完再转回低精度写回 HBM。

---

## 3. AI 算子必背数学速查表

| 算子 | 数学公式 | 算量 / 访存核心特征 |
|---|---|---|
| **GEMM** | $C_{M\times N} = A_{M\times K} \cdot B_{K\times N}$ | 总计算量 **$2MNK$ FLOPs**；总访存 $(MK + KN + MN)\cdot b$ Bytes |
| **Softmax** | $y_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}},\ m = \max(x)$ | 需 2 次归约（求 max、求 sum），纯 **Memory-Bound** |
| **RMSNorm** | $y = \frac{x}{\sqrt{\frac{1}{D}\sum x_i^2 + \epsilon}} \odot \gamma$ | 比 LayerNorm 省掉减均值，Llama/Qwen 标配，纯 **Memory-Bound** |
| **SiLU / SwiGLU** | $\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$；$\text{SwiGLU} = \text{SiLU}(xW_1) \odot (xW_2)$ | 逐元素激活，必须与前后算子融合以省 HBM 读写 |
| **RoPE** | 按两维一组旋转：$(x_0\cos\theta - x_1\sin\theta,\ x_0\sin\theta + x_1\cos\theta)$ | 注入相对位置信息，可直接原地（In-place）计算 |

### 心算练习（面试高频手算题！）

> **题**：Llama 某层隐藏维度 `D = 4096`，FP16 下单次 Decode（`M = 1`）做一次 `[1, 4096] × [4096, 4096]` Linear：
> - 计算量 = $2 \times 1 \times 4096 \times 4096 \approx 3.35 \times 10^7$ FLOPs
> - 访存量 $\approx$ 权重大小 = $4096 \times 4096 \times 2\text{ B} = 32\text{ MB}$
> - **算术强度 AI** $= \frac{2MNK}{KN \cdot 2} = M = \mathbf{1\text{ FLOP/B}}$！（彻底 Memory-Bound！）
> - 若换 **W4A16（0.5B/权重）**：访存量降为 `8 MB`，**AI 翻 4 倍变成 `4 FLOP/B`**，理论上直接提速近 4 倍！

---

## 4. 对照本仓库代码

- `DTypeSizeBits`（含 `INT4` 4-bit 打包字节计算）与 `ComputeRowMajorStrides`：[types.cpp](../../src/core/types.cpp)
- 零拷贝 `Tensor::View()` 与连续性判断 `IsContiguous()`：[tensor.cpp](../../src/core/tensor.cpp)
- `GoldenVerifier`（`max_abs`、`Cosine`、`SNR`）：[verifier.cpp](../../src/debug/verifier.cpp)
