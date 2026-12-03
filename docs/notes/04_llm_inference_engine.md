# L4：大语言模型（LLM）推理引擎架构

核心目标：掌握主流 Decoder-Only Transformer 的算子组成、Prefill 与 Decode 两阶段瓶颈差异，以及 FlashAttention 与 Paged KV Cache 的核心机制。

---

## 1. Transformer 单层数据流与瓶颈分布（Llama / Qwen 架构）

```mermaid
flowchart TD
    X["输入隐藏状态 [B, S, D]"] --> N1["RMSNorm（访存受限）"]
    N1 --> QKV["Q / K / V 线性投影 GEMM\nPrefill：算力受限 | Decode：带宽受限"]
    QKV --> ROPE["RoPE 旋转位置编码（访存受限）"]
    ROPE --> KV["KV Cache 更新与读取（显存容量与带宽核心开销）"]
    KV --> ATTN["GQA Attention / FlashAttention\nPrefill：算力与片上 SRAM | Decode：KV 读取带宽"]
    ATTN --> OPROJ["O 线性投影 GEMM"]
    OPROJ --> ADD1["Residual Add（可与下一 RMSNorm 融合）"]
    X -. 残差旁路 .-> ADD1
    ADD1 --> N2["RMSNorm（访存受限）"]
    N2 --> FFN["SwiGLU FFN：Gate/Up GEMM -> SiLU*Mul -> Down GEMM"]
    FFN --> ADD2["Residual Add -> 输出至下一层"]
    ADD1 -. 残差旁路 .-> ADD2
```

---

## 2. Prefill 与 Decode 阶段对比

| 维度 | Prefill（提示词编码阶段） | Decode（自回归逐 Token 生成阶段） |
|---|---|---|
| **单步序列长度** | 完整 Prompt（`S = 512–32K`） | 单步 1 个新 Token（`S = 1`） |
| **线性层形态** | 矩阵 × 矩阵（GEMM） | 向量 × 矩阵（GEMV / 小 Batch GEMM） |
| **算术强度 AI** | 高（数十至上百 FLOPs/B） | 低（`M=1` 时约 `0.5–1 FLOP/B`） |
| **主导硬件瓶颈** | 算力受限（Compute-Bound） | 带宽受限（Memory-Bound，权重与 KV Cache 读取） |
| **核心服务指标** | TTFT（首 Token 延迟） | TPOT（单 Token 生成延迟）及系统总吞吐 |
| **关键优化技术** | 矩阵核映射、FlashAttention、W8A8 | W4A16 权重量化、Continuous Batching、Paged KV Cache、Graph Replay |

---

## 3. FlashAttention：消除 $O(N^2)$ 中间显存读写

标准 Attention 需将规模为 $N \times N$ 的注意力得分矩阵 $S = QK^T$ 与概率矩阵 $P = \text{softmax}(S)$ 写回 HBM 再读出；FlashAttention 通过片上分块与 Online Softmax 将 HBM 访问复杂度降至 $O(N)$：

```mermaid
flowchart LR
    subgraph Naive["标准 Attention：O(N^2) HBM 读写"]
        A1["读取 Q, K (HBM)"] --> A2["计算 S=QK^T 并写回 HBM"] --> A3["读 S 做 Softmax 并写回 HBM"] --> A4["读 P, V 计算 O"]
    end
    subgraph Flash["FlashAttention：O(N) HBM 读写（片上闭环）"]
        F1["分块载入 Q, K, V 至片上 SRAM"] --> F2["片上执行 Online Softmax\n增量维护局部最大值 m 与归一化分母 l"] --> F3["仅将最终输出 O 写回 HBM"]
    end
```

- **Online Softmax 核心原理**：遍历 `K, V` 分块时动态维护当前行最大值 $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{cur}})$ 与归一化系数 $l_{\text{new}}$，按指数比例因子 $e^{m_{\text{old}} - m_{\text{new}}}$ 实时修正已有累加输出，无需提前物化完整注意力矩阵。

---

## 4. KV Cache 内存管理：从连续预分配到 Paged KV Cache

自回归生成阶段需缓存历史 Token 的 `K, V` 向量以避免重复计算。长上下文与高并发下，KV Cache 显存占用与碎片率成为主要系统瓶颈：

```text
【传统连续预分配（按最大上下文长度预留，存在大量内部碎片）】
请求 A（当前长度 3，上限 8）: [K0][K1][K2][空][空][空][空][空]  （62.5% 空间闲置）
请求 B（当前长度 2，上限 8）: [K0][K1][空][空][空][空][空][空]  （75.0% 空间闲置）

【Paged KV Cache（借鉴操作系统虚拟内存分页机制）】
逻辑页表（Block Table）                 物理显存池（定长 KV Block，如每块 16 Tokens）
  请求 A: [Block 0 -> 物理块 #3] ────►  [#0: 请求 B-0] [#1: 空闲]      [#2: 请求 A-1]
          [Block 1 -> 物理块 #2] ──┐    [#3: 请求 A-0] [#4: 空闲]      [#5: 共享前缀块]
  请求 B: [Block 0 -> 物理块 #0] ──┘
  收益：1) 消除内部与外部显存碎片；2) 支持多请求通过引用计数零拷贝共享公共前缀（Prefix Caching）。
```

---

## 5. 仓库代码映射

- Prefill 与 Decode 算术强度基准对比：[bench_gemm.cpp](../../benchmarks/bench_gemm.cpp)
- Milestone 4 极简推理引擎规划：[workloads/tiny_llm/README.md](../../workloads/tiny_llm/README.md)
