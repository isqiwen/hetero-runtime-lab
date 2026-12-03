# 06. 异构硬件架构与 Roofline 性能模型

核心目标：区分 CPU、GPU 与自研 NPU 的存储及执行特征，掌握使用 Roofline 模型快速判定算子性能瓶颈的方法。

---

## 1. CPU、GPU 与自研 NPU 架构对比

```mermaid
flowchart LR
    subgraph CPU["CPU（通用低延迟）"]
        C1["多级硬件缓存 + 复杂控制逻辑"] --- C2["少量高性能通用核心"]
    end
    subgraph GPU["GPU（大规模数据并行）"]
        G1["硬件 Cache (L1/L2) + SharedMem"] --- G2["海量并行线程 + Tensor Core"]
    end
    subgraph NPU["自研 NPU / 专用 AI 加速器"]
        N1["独立 DMA + 软件管理片上 SRAM"] --- N2["专用 Cube 矩阵单元 + Vector 向量单元"]
    end
```

| 维度 | CPU | GPU（如 RTX 4060 Ti） | 自研 NPU（如 SimNPU / 典型 DSA） |
|---|---|---|---|
| **核心优势** | 分支控制强、通用性高 | 高吞吐、编程模型成熟 | 矩阵乘加能效比高、片上数据流可定制 |
| **片上存储管理** | 硬件全自动管理 Cache | 硬件 Cache + 可编程 SharedMem | 显式片上 SRAM（Scratchpad），需编译器与 Runtime 调度 |
| **数据搬运方式** | 访存指令隐式触发 | 线程访存 / `cp.async` | 独立 DMA 引擎，与计算单元异步并行 |
| **Runtime 关注重点** | 线程亲和性与 SIMD 向量化 | Launch 开销与多 Stream 并发 | DMA 调度、SRAM 分块、对齐约束与跨引擎 Fence 同步 |

---

## 2. 异构系统存储层级与带宽差距

在现代 AI 芯片中，数据搬运的时间与能耗成本远高于浮点乘加运算本身：

```mermaid
flowchart LR
    H["`Host DRAM (DDR5)
    数十 GB/s | 大容量`"]
    PCIe["`PCIe 总线
    约 25 GB/s (Gen4 x16)`"]
    HBM["`Device HBM / 显存
    300–3000 GB/s`"]
    SRAM["`片上 SRAM / SharedMem
    10+ TB/s | 数百 KB 至数 MB`"]
    PE["`Cube / Tensor Core
    数十至数百 TFLOPS`"]

    H <--> PCIe <--> HBM <--> SRAM <--> PE
```

**存储优化三项基本原则**：
1. **减少跨 PCIe 传输**：模型权重与 KV Cache 应常驻设备 HBM，避免逐层在 Host 与 Device 间往返拷贝。
2. **提升片上数据复用**：受限于片上 SRAM 容量，大张量需通过分块（Tiling）载入片上并充分复用后再写回。
3. **关注算力与带宽失配**：计算峰值增速远快于 HBM 带宽增速，导致大量访存密集型算子受限于内存带宽。

---

## 3. Roofline 性能模型

Roofline 模型通过**算术强度（AI，Arithmetic Intensity）**建立算子特征与硬件天花板的直接映射：

$$\text{AI} = \frac{\text{总浮点计算量 (FLOPs)}}{\text{总 HBM 读写字节数 (Bytes)}}$$

硬件拐点（Ridge Point）：$\text{Ridge} = \frac{\text{峰值算力 (GFLOPS)}}{\text{HBM 带宽 (GB/s)}}$

```text
性能 (GFLOPS)
  ^
  |               /========================  峰值算力上限（Compute-Bound 算力受限）
  |              /|
  |             / |  优化方向：提升矩阵单元利用率、优化分块与双缓冲
  |            /  |
  |           /   |
  |          /    |  拐点 Ridge Point（SimNPU：16384 / 512 = 32 FLOPs/B）
  |         /     |
  |  带宽斜坡      |
  | (Memory-Bound)
  |   优化方向：算子融合、权重量化、合并访存
  +---------------*------------------------> 算术强度 AI (FLOPs / Byte)
    Decode(M=1)   Ridge        Prefill(M=512)
    AI ≈ 0.5                   AI ≈ 128
```

| 所在区域 | 典型算子 | 硬件表现 | 对应优化手段 |
|---|---|---|---|
| **左侧斜坡（Memory-Bound）** | LLM Decode（`M=1`）、RMSNorm、RoPE、Softmax、Elementwise | 计算单元空转等待数据 | 算子融合（减少中间读写）、权重量化（W4A16/W8A16）、优化合并访存 |
| **右侧平顶（Compute-Bound）** | LLM Prefill 大尺寸 GEMM、大尺寸卷积 | 带宽充足，性能取决于计算效率 | 矩阵核指令映射、分块尺寸调优、DMA 与计算双缓冲重叠 |

---

## 4. 实验验证

```bash
# 运行 LLM Decode (M=1,8) 与 Prefill (M=128,512) 基准并绘制 Roofline 图
# 结果输出至 outputs/benchmarks/gemm.csv 与 outputs/plots/roofline_simnpu.png
make bench
```

可重点观察以下两点实测现象：
- `M=1` 时算术强度仅约 `0.5 FLOPs/B`，位于典型的 Memory-Bound 区域。
- 在 RTX 4060 Ti 上，`M=8` 与 `M=1` 的单次执行时间接近（约 `30.5 us`），而有效吞吐提升约 8 倍，验证了 Decode 阶段 Batching 提高算术强度的物理机制。
