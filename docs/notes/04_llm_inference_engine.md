# L4 大语言模型（LLM）推理引擎全景图

> 一句话主旨：**LLM 推理分两半——Prefill 拼算力（像批处理），Decode 拼带宽（像读硬盘）。**

---

## 1. 一图看懂 Llama / Qwen 单层结构与瓶颈分布

```mermaid
flowchart TD
    X["输入 Hidden States [B, S, D]"] --> N1["RMSNorm (Memory-Bound)"]
    N1 --> QKV["Q / K / V Linear GEMM\nPrefill: Compute-Bound | Decode: Memory-Bound"]
    QKV --> ROPE["RoPE 旋转位置编码 (Memory-Bound)"]
    ROPE --> KV["写入 / 读取 KV Cache (HBM 显存大户)"]
    KV --> ATTN["GQA Attention / FlashAttention\nPrefill: 算力+SRAM | Decode: KV 带宽受限"]
    ATTN --> OPROJ["O Projection Linear GEMM"]
    OPROJ --> ADD1["Residual Add (可与下一 RMSNorm 融合)"]
    X -. 残差连接 .-> ADD1
    ADD1 --> N2["RMSNorm (Memory-Bound)"]
    N2 --> FFN["SwiGLU FFN: Gate/Up GEMM -> SiLU*Mul -> Down GEMM"]
    FFN --> ADD2["Residual Add -> 下一层"]
    ADD1 -. 残差连接 .-> ADD2
```

---

## 2. Prefill vs Decode 核心差异速查表

| 维度 | Prefill（首字生成阶段） | Decode（逐字生成阶段） |
|---|---|---|
| **输入形状** | 整个 Prompt（`seq_len = 512~32K`） | 每次仅 1 个新 Token（`seq_len = 1`） |
| **矩阵形态** | 矩阵 × 矩阵（**GEMM**） | 向量 × 矩阵（**GEMV**，或小 Batch GEMM） |
| **算术强度 AI** | 高（几十~上百 FLOPs/B） | 极低（`M=1` 时约 `0.5~1 FLOP/B`） |
| **硬件瓶颈** | **Compute-Bound（算力受限）** | **Memory-Bound（权重 + KV HBM 带宽受限）** |
| **业务指标** | **TTFT**（首 Token 延迟） | **TPOT**（每 Token 延迟）& 系统总吞吐 |
| **核心优化手段** | Tensor Core/Cube、FlashAttention、W8A8 | **W4A16 仅权重量化、Batching、Paged KV Cache、Graph Replay 降 Launch 开销** |

---

## 3. 为什么长文本必须用 FlashAttention？

传统 Attention 要把庞大的注意力得分矩阵 $S = QK^T$（大小 $N \times N$）完整写回 HBM 再读出来做 Softmax：

```mermaid
flowchart LR
    subgraph Naive["传统 Attention: O(N^2) HBM 流量 (爆显存又慢)"]
        A1["Q,K (HBM)"] --> A2["算 S=QK^T -> 写回 HBM"] --> A3["读 S -> Softmax -> 写回 HBM"] --> A4["读 P,V -> 算 O"]
    end
    subgraph Flash["FlashAttention: O(N) HBM 流量 (片上闭环)"]
        F1["按块把 Q,K,V 搬进 SRAM"] --> F2["片上在线 Online Softmax\n动态修正最大值 m 与分母 l"] --> F3["只把最终结果 O 写回 HBM!"]
    end
```

**一句话记住 Online Softmax**：
不需要看完全部 $N$ 个分数才算归一化——每来一块新的 `K, V`，只要记录当前的局部最大值 $m$ 和指数和 $l$，按比例缩放旧累加值即可无损合并！

---

## 4. KV Cache 演进：从显存碎片到 Paged KV Cache

推理时为了不重复算历史 Token 的 `K, V`，必须把它们缓存下来。长文本 + 高并发时，KV Cache 很容易吃光显存：

```text
【传统连续 KV Cache（预留最大长度，严重浪费！）】
请求 A (当前长 3，上限 8): [K0][K1][K2][空][空][空][空][空]  <-- 62% 内部碎片！
请求 B (当前长 2，上限 8): [K0][K1][空][空][空][空][空][空]  <-- 75% 内部碎片！

【Paged KV Cache（类比操作系统虚拟内存分页，vLLM 核心思想）】
逻辑块表 (Block Table)                物理显存池 (固定大小 KV Block，如每块存 16 Tokens)
  请求 A: [Block 0 -> 物理#3] ──────►  [#0: 请求B-0] [#1: 空闲]    [#2: 请求A-1]
          [Block 1 -> 物理#2] ──┐      [#3: 请求A-0] [#4: 空闲]    [#5: 共享SystemPrompt]
  请求 B: [Block 0 -> 物理#0] ──┘
  收益：1) 几乎零显存碎片；2) 不同请求可零拷贝共享前缀 Prompt！
```

---

## 5. 本仓库对应位置

- Prefill vs Decode 量化对比实验：[bench_gemm.cpp](../../benchmarks/bench_gemm.cpp)
- 端到端极简 LLM 规划（Milestone 4）：[workloads/tiny_llm/README.md](../../workloads/tiny_llm/README.md)
