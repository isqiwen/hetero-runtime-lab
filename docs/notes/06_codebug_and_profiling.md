# L6 芯片软硬件协同调试与性能分析实战

> 一句话主旨：**Bring-up 排错不靠猜——精度靠“二分 + Golden Diff + 查指令”，性能靠“Perfetto 找空隙 + Roofline 定方向”。**

---

## 1. 精度不对（掉点 / 乱码 / NaN）排查决策树

```mermaid
flowchart TD
    S["现象：模型输出精度异常 / NaN"] --> A["1. 固定随机种子与输入\n跑 CPU FP32 Golden vs 芯片/仿真器"]
    A --> B{"整网输出有 NaN / Inf ?"}
    B -- 是 --> C["查除零 / Softmax 未减 max\nFP16 溢出 / 未初始化脏内存"]
    B -- 否 --> D["2. 逐层二分定位 (Layer-wise Bisection)\n锁定首个 Cosine < 0.999 的算子"]
    D --> E["3. Dump 该算子输入 + CommandPacket\n脱离整网做单算子最小复现"]
    E --> F{"对照 5 大硬件高频根因清单"}
    F --> R1["DMA 地址/长度未对齐 (如 256B)"]
    F --> R2["上下游 Layout 不一致 (ND 当 NZ 读)"]
    F --> R3["缺 Fence 同步导致 RAW/WAR 竞态"]
    F --> R4["累加器位宽不够 (INT8 未用 INT32 累加)"]
    F --> R5["量化 Scale / Zero-Point 维度或广播错"]
```

### Golden Diff 指标怎么读？（对应 `src/debug/verifier.cpp`）

| 指标 | FP32 正常参考 | FP16 / 量化参考 | 异常通常意味着什么 |
|---|---|---|---|
| **Cosine Similarity** | `> 0.99999` | `> 0.999` (W4A16 `> 0.99`) | 低于 `0.99` 通常是 **布局错位 / Stride 错 / 同步踩踏** |
| **SNR (信噪比 dB)** | `> 80 dB` | `> 25~40 dB` | 比 `max_abs` 更稳，能反映整体能量误差 |
| **Max Abs / Rel Err** | `< 1e-4` | 视幅值与动态范围 | 定位单个 outlier / 边界越界（重点看 `worst_index` 在不在行尾/Tile 边界！） |

> **小技巧**：如果 `worst_index` 总是出现在 `16`、`64`、`256` 附近或矩阵最后几行/列，**90% 是 Tiling 边界处理（Tail Tile）或 DMA 对齐问题**！

---

## 2. 性能不达标排查决策树

```mermaid
flowchart TD
    P["现象：端到端吞吐 / 延迟不达标"] --> T["1. 导出 Perfetto Trace (trace.json)\n看 Host + DMA + Cube/GPU 多泳道时间线"]
    T --> G{"泳道之间有没有大片空白？"}
    G -- "Kernel 之间有空白" --> H["病症 A：Host Launch Bound\n对策：算子融合 / Graph Replay / 减少同步"]
    G -- "DMA 与 Cube 交替干等" --> B["病症 B：Pipeline Bubble\n对策：开双缓冲 / 拆细 Fence / 多 Stream"]
    G -- "硬件泳道基本铺满" --> R["2. 画单个热点算子 Roofline 图"]
    R -- 左侧斜坡 --> M["Memory-Bound\n对策：融合省读写 / W4A16 量化 / 优化合并访存"]
    R -- 右侧平顶但远低于峰值 --> C["Compute 利用率低\n对策：调大 Tile / 消 Bank Conflict / 映射 Cube"]
```

---

## 3. Perfetto 时间线“三类典型病症”一图识别

```text
【病症 A：Host Launch Bound（碎 Kernel 发射慢，设备在发呆）】
Host: [Launch][Launch][Launch][Launch]
Dev :   [Op1]   [Op2]   [Op3]   [Op4]     <-- 空隙全是 CPU 发射/同步开销！

【病症 B：Sync Bubble（DMA 与 Cube 没重叠）】
DMA : [Load 0]       [Load 1]       [Load 2]
Cube:        [Calc 0]       [Calc 1]       [Calc 2]  <-- 没开双缓冲或 Fence 太粗！

【健康状态：流水线打满（DMA 与 Cube 高度重叠）】
DMA : [Load 0][Load 1][Load 2][Load 3]
Cube:        [Calc 0][Calc 1][Calc 2][Calc 3]        <-- Overlap -> 85%+！
```

---

## 4. 本仓库实操命令（现在就能跑）

```bash
# 1. 运行跨后端校验 + 导出 Trace & 指令流快照
#    默认输出到 outputs/traces/simnpu_gemm.trace.json 和 outputs/dumps/commands/simnpu_gemm.cmd.txt
./build/cuda-release/hrl_cli --m 256 --n 256 --k 256 --cmd-dump

# 2. 用脚本统计各硬件引擎利用率与 DMA/Cube 重叠率
python3 tools/inspect_trace.py

# 3. 打开 https://ui.perfetto.dev 拖入 outputs/traces/simnpu_gemm.trace.json 直观查看泳道图
```

**观察本仓库实测现象**：
在单次 `hrl_cli` 中你会发现 `PCIE_DMA` 占了 ~89% 总耗时 —— 这在视觉上直接证明了 **为什么推理引擎必须让权重常驻 HBM、并把 H2D 与计算做异步流水**！
