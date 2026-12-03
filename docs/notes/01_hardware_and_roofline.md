# L1 硬件基础与 Roofline 瓶颈直觉

> 一句话主旨：**AI 芯片大部分时间不是在“算不过来”，而是在“等数据搬过来”。**

---

## 1. CPU vs GPU vs 自研 NPU 对比

```mermaid
flowchart LR
    subgraph CPU["CPU (通用少核)"]
        C1["大缓存 + 复杂分支预测"] --- C2["少量强算力核心"]
    end
    subgraph GPU["GPU (海量并行)"]
        G1["硬件 Cache (L1/L2) + SharedMem"] --- G2["成千上万线程 + Tensor Core"]
    end
    subgraph NPU["自研 NPU / AI 加速器"]
        N1["显式 DMA + 片上 SRAM (软件管)"] --- N2["专用 Cube 矩阵单元 + Vector 向量单元"]
    end
```

| 维度 | CPU | GPU (如 RTX 4060 Ti) | 自研 NPU (如 SimNPU / 昇腾 / TPU) |
|---|---|---|---|
| **核心优势** | 逻辑控制强、通用 | 吞吐高、编程生态成熟 | 矩阵能效比极高、架构可定制 |
| **片上存储** | 硬件自动管理 Cache | Cache 自动 + SharedMem 手动 | **显式 SRAM (Scratchpad)，必须由编译器/Runtime 手动管理** |
| **数据搬运** | 访存指令隐式触发 | 线程访存 / `cp.async` | **独立 DMA 引擎**，与计算引擎异步并行 |
| **Runtime 痛点** | 线程调度 / SIMD | Launch 开销 / Stream 并发 | **DMA 调度、SRAM 分块、对齐、软硬件同步 Fence** |

---

## 2. 为什么“搬数据”比“算数”贵得多？

可以把芯片内存层级想象成 **做菜场景**：

```mermaid
flowchart LR
    H["Host 内存 (DDR5)\n城外总仓 | 几十 GB/s | 容量大"]
    PCIe["PCIe 总线\n进城高速 | ~25 GB/s"]
    HBM["Device HBM/显存\n厨房冰箱 | 300~3000 GB/s"]
    SRAM["片上 SRAM / SharedMem\n案板桌面 | 10+ TB/s | 仅几 MB"]
    PE["Cube / Tensor Core\n厨师切菜 | 几十~上百 TFLOPS"]

    H <--> PCIe <--> HBM <--> SRAM <--> PE
```

**3 条黄金铁律**：
1. **PCIe 最慢**：权重和 KV Cache 必须常驻 HBM，严禁每层来回 H2D/D2H。
2. **SRAM 极快但极小**：大矩阵装不下，必须切块（Tiling）搬进 SRAM 反复复用。
3. **算得越快，越容易饿肚子**：算力每代翻倍，HBM 带宽增长慢，导致越来越多算子卡在搬运上。

---

## 3. 10 秒看懂 Roofline 模型

Roofline 只看一个核心指标 —— **算术强度（AI, Arithmetic Intensity）**：

$$\text{AI} = \frac{\text{总浮点计算量 (FLOPs)}}{\text{总 HBM 读写字节数 (Bytes)}}$$

硬件拐点（Ridge Point）：$\text{Ridge} = \frac{\text{峰值算力 (GFLOPS)}}{\text{HBM 带宽 (GB/s)}}$

```text
性能 (GFLOPS)
  ^
  |               /========================  峰值算力天花板 (Compute-Bound 算力受限)
  |              /|
  |             / |  <-- 优化方向：提 Cube/Tensor Core 利用率、双缓冲
  |            /  |
  |           /   |
  |          /    |  <-- 拐点 Ridge Point (SimNPU: 16384 / 512 = 32 FLOPs/B)
  |         /     |
  |  带宽斜坡      |
  | (Memory-Bound)
  |   优化方向：融合算子 / 量化减字节 / 提复用
  +---------------*------------------------> 算术强度 AI (FLOPs / Byte)
    Decode(M=1)   Ridge        Prefill(M=512)
    AI ≈ 0.5                   AI ≈ 128
```

### 一眼判断优化方向

| 落点区域 | 典型算子 | 症状 | 有效手段 |
|---|---|---|---|
| **左侧斜坡（Memory-Bound）** | LLM Decode (`M=1`)、RMSNorm、RoPE、Softmax、Elementwise | 计算单元闲着等数据 | **算子融合**（省中间读写）、**权重量化**（W4A16/W8A16）、**布局合并访存** |
| **右侧平顶（Compute-Bound）** | LLM Prefill 大 GEMM、大 Conv | 带宽够用，算力吃满或卡流水 | **Cube/Tensor Core 映射**、**Tiling 提复用**、**DMA/计算双缓冲** |

---

## 4. 本仓库动手验证

```bash
# 运行 LLM Decode (M=1,8) vs Prefill (M=128,512) 对比实验并画 Roofline 图
# 结果自动归档至 outputs/benchmarks/gemm.csv 与 outputs/plots/roofline_simnpu.png
./build/cuda-release/benchmarks/bench_gemm
python3 tools/plot_roofline.py --device SimNPU
```

**重点观察输出中的 2 个现象**：
- `M=1` 时 `AI = 0.5`，落在 **Memory-Bound**；
- `M=8` 在 RTX 4060 Ti 上耗时与 `M=1` 几乎相同（`~30.5 us`），但有效算力翻了 **8 倍** —— 这就是 LLM Batching 免费涨吞吐的物理原因。
