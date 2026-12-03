# 11. 软硬件协同调试与性能分析方法

核心目标：建立芯片仿真与早期 Bring-up 阶段的标准化排错流程——精度问题依靠“参考真值比对 + 逐层二分 + 指令核查”，性能问题依靠“Perfetto 时间线定界 + Roofline 归因”。

---

## 1. 精度异常排查决策树

```mermaid
flowchart TD
    S["现象：模型输出精度偏差或出现 NaN/Inf"] --> A["`1) 固定随机种子与输入张量
    运行 CPU FP32 参考后端与目标设备`"]
    A --> B{"输出是否包含 NaN 或 Inf ?"}
    B -- 是 --> C["`优先排查：除零、Softmax 未做 max 归一化
    FP16 数值上溢、未初始化设备内存`"]
    B -- 否 --> D["`2) 逐层二分定位（Layer-wise Bisection）
    锁定首个余弦相似度低于阈值的算子`"]
    D --> E["`3) 导出该算子输入张量与 CommandPacket
    构建独立单算子最小复现用例`"]
    E --> F{"对照五类硬件高频根因逐项排查"}
    F --> R1["DMA 源/目的地址或长度未满足 256B 对齐"]
    F --> R2["上下游算子 Layout 不一致（如 ND 与 NZ 混用）"]
    F --> R3["跨引擎缺少 Fence 同步引发 RAW/WAR 数据竞争"]
    F --> R4["低精度乘加未使用 FP32/INT32 累加器"]
    F --> R5["量化 Scale / Zero-Point 轴维度或广播配置错误"]
```

### Golden Diff 校验指标参考（对应 `src/debug/verifier.cpp`）

| 指标 | FP32 参考阈值 | FP16 / 量化参考阈值 | 异常典型含义 |
|---|---|---|---|
| **Cosine Similarity** | `> 0.99999` | `> 0.999`（W4A16 `> 0.99`） | 低于 `0.99` 通常指示布局错位、Stride 配置错误或同步数据踩踏 |
| **SNR（信噪比）** | `> 80 dB` | `> 25–40 dB` | 反映整体误差能量占比，对局部极值不如 `max_abs` 敏感 |
| **Max Abs / Rel Err** | `< 1e-4` | 视张量幅值与量化位宽而定 | 结合 `worst_index` 定位局部越界（若集中在 `16/64/256` 边界多为 Tail Tile 问题） |

---

## 2. 性能瓶颈排查决策树

```mermaid
flowchart TD
    P["现象：端到端吞吐或延迟未达预期"] --> T["`1) 导出 Perfetto Trace（trace.json）
    观测 Host、PCIe DMA、片上 DMA 与计算引擎泳道`"]
    T --> G{"硬件泳道是否存在显著空闲间隙？"}
    G -- "算子间存在 Host 空隙" --> H["`类型 A：Host 发射受限（Launch Bound）
    措施：算子融合、Graph Replay、消除多余同步`"]
    G -- "DMA 与计算交替串行" --> B["`类型 B：流水线气泡（Pipeline Bubble）
    措施：启用双缓冲、细化 Fence 粒度、多 Stream 并发`"]
    G -- "硬件泳道接近饱和" --> R["2) 绘制热点算子 Roofline 图"]
    R -- 位于左侧带宽斜坡 --> M["`Memory-Bound（访存受限）
    措施：算子融合、W4A16 权重量化、优化合并访存`"]
    R -- 位于右侧平顶下方 --> C["`Compute 利用率偏低
    措施：调整分块尺寸、消除 Bank 冲突、优化指令映射`"]
```

---

## 3. Perfetto 时间线典型模式识别

```text
【模式 A：Host 发射受限（短算子间隙由 CPU 发射与同步主导）】
Host: [Launch][Launch][Launch][Launch]
Dev :   [Op1]   [Op2]   [Op3]   [Op4]

【模式 B：同步气泡（DMA 搬运与 Cube 计算未能重叠）】
DMA : [Load 0]       [Load 1]       [Load 2]
Cube:        [Calc 0]       [Calc 1]       [Calc 2]

【目标状态：双缓冲流水饱和（DMA 与 Cube 高度重叠）】
DMA : [Load 0][Load 1][Load 2][Load 3]
Cube:        [Calc 0][Calc 1][Calc 2][Calc 3]
```

---

## 4. 仓库实测工作流

```bash
# 运行跨后端校验并输出 Trace 与指令流至 outputs/traces/ 和 outputs/dumps/commands/
make demo
```

将生成的 `outputs/traces/simnpu_gemm.trace.json` 导入 `https://ui.perfetto.dev` 可直观查看各硬件引擎时间线。单算子演示中 `PCIE_DMA` 占总时长约 89%，定量说明了权重常驻 HBM 与异步 H2D 流水线在推理系统中的必要性。
